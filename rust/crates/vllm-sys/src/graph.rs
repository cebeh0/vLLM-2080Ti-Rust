// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA graphs of libtorch (`at::cuda::CUDAGraph`), captured as
//! `with torch.cuda.graph(graph, pool, stream=stream)` does.
//!
//! A capture records kernel launches instead of running them, and a replay
//! launches them all with one call. What the graph keeps are addresses and
//! argument values: a replay reads and writes the same memory as the capture,
//! and every decision the host took during the capture is fixed. While it
//! records, the host must not wait for the device or read from it.
//!
//! Tensors created while a graph is recorded lie in its [`GraphPool`]. Tensors
//! from outside must live as long as the graph; [`GraphPool::capture`] keeps
//! those it is given.
//!
//! All ranks of a group capture and replay in the same order, since a graph
//! holds their collectives. Captures with collectives run inside
//! [`crate::dist::TpCommunicator::graph_capture`].

use std::any::Any;
use std::cell::RefCell;
use std::fmt;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::thread;

use crate::error::{check, Error, Result};
use crate::stream::Stream;
use crate::tensor::Tensor;
use crate::{cuda, ffi};

/// Memory pool of graphs (`torch.cuda.graph_pool_handle()`) together with the
/// stream they are captured on.
///
/// The graphs reuse each other's freed memory, so what one graph leaves in the
/// pool lasts only until the next graph of the pool is replayed, unless a
/// tensor on it was alive while the other was captured. They also share the
/// cuBLAS workspace that libtorch keeps for the stream.
pub struct GraphPool {
    shared: Rc<PoolShared>,
}

impl fmt::Debug for GraphPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphPool")
            .field("raw", &self.shared.raw)
            .field("stream", &self.shared.stream)
            .field("graphs", &self.shared.graphs.borrow().len())
            .finish_non_exhaustive()
    }
}

/// What lives until the pool and its last graph are gone.
///
/// libtorch frees the stream's cuBLAS workspace with any graph of the stream
/// that it destroys (`CUDAGraph::reset`), also after a failed capture, while
/// the other graphs would go on using it. So all of them are destroyed
/// together, here.
struct PoolShared {
    raw: ffi::VsMempool,
    stream: Stream,
    graphs: RefCell<Vec<NonNull<ffi::VsGraph>>>,
    /// What the graphs use besides tensors. Dropped after the graphs.
    used: RefCell<Vec<Rc<dyn Any>>>,
}

impl Drop for PoolShared {
    fn drop(&mut self) {
        // A replay may still run. An error of the device does not keep the
        // memory in use. A rank that panics must not wait: the replay may be
        // stuck in a collective.
        if !thread::panicking() {
            let _ = cuda::synchronize(self.stream.device());
        }
        for graph in self.graphs.get_mut().drain(..) {
            // SAFETY: graph was returned by vs_graph_new and is released
            // exactly once, here; every Graph that knows it holds this value.
            unsafe { ffi::vs_graph_free(graph.as_ptr()) }
        }
    }
}

impl GraphPool {
    /// A new pool whose graphs are captured on `stream`. The stream must not
    /// be the device's default stream, which cannot record, nor that of
    /// another pool.
    ///
    /// The pool takes device memory with its first capture and gives it back
    /// to the allocator when it and all its graphs are dropped.
    pub fn new(stream: Stream) -> Result<Self> {
        let mut raw = ffi::VsMempool::default();
        // SAFETY: raw is a valid out-pointer.
        check(unsafe { ffi::vs_graph_pool_handle(&mut raw) })?;
        Ok(Self {
            shared: Rc::new(PoolShared {
                raw,
                stream,
                graphs: RefCell::new(Vec::new()),
                used: RefCell::new(Vec::new()),
            }),
        })
    }

    pub fn stream(&self) -> Stream {
        self.shared.stream
    }

    /// Keeps `value` until the pool's graphs are destroyed.
    pub(crate) fn keep(&self, value: Rc<dyn Any>) {
        self.shared.used.borrow_mut().push(value);
    }

    /// Records what `record` launches on the pool's stream, which is the
    /// current stream meanwhile. Returns the graph and `record`'s value;
    /// tensors in it lie in the pool, and their contents come with the first
    /// replay.
    ///
    /// As `torch.cuda.graph` does, this first waits for the device and gives
    /// the allocators' unused memory back.
    ///
    /// The same work must have run once on the pool's stream before, as the
    /// reference's warm-up does for every shape. Otherwise what libtorch sets
    /// up on first use, such as the cuBLAS workspace, takes up the pool, and
    /// the driver cannot get memory for a kernel's first launch back from the
    /// allocator.
    ///
    /// `external` are the tensors from outside the pool that a caller could
    /// drop too early; the graph keeps them.
    ///
    /// If `record` fails, the capture is given up and its error returned.
    /// `record` must pass on every error of a recorded operation: work it had
    /// launched before it failed is in the graph, such as a copy into host
    /// memory that is freed by the time of the replay.
    pub fn capture<T>(
        &self,
        external: &[&Tensor],
        record: impl FnOnce() -> Result<T>,
    ) -> Result<(Graph, T)> {
        /// Ends the capture if `record` failed or panicked.
        struct Recording {
            graph: NonNull<ffi::VsGraph>,
            finished: bool,
        }
        impl Drop for Recording {
            fn drop(&mut self) {
                if !self.finished {
                    // SAFETY: the pool keeps the graph handle live. An error
                    // adds nothing to the one that brought us here.
                    unsafe { ffi::vs_graph_capture_abandon(self.graph.as_ptr()) };
                }
            }
        }

        let external = external
            .iter()
            .map(|tensor| tensor.shallow_clone())
            .collect::<Result<_>>()?;
        cuda::synchronize(self.shared.stream.device())?;
        cuda::empty_cache()?;
        cuda::host_empty_cache()?;
        let graph = self.new_graph()?;
        let _current = self.shared.stream.guard()?;
        // SAFETY: the graph handle is live; the pool id is a value of the shim.
        check(unsafe { ffi::vs_graph_capture_begin(graph.as_ptr(), self.shared.raw) })?;
        let mut recording = Recording {
            graph,
            finished: false,
        };
        let value = record()?;
        recording.finished = true;
        // SAFETY: the graph handle is live and records on the current stream.
        check(unsafe { ffi::vs_graph_capture_end(graph.as_ptr()) })?;
        let graph = Graph {
            ptr: graph,
            external,
            _pool: Rc::clone(&self.shared),
        };
        Ok((graph, value))
    }

    /// An empty graph, owned by the pool.
    fn new_graph(&self) -> Result<NonNull<ffi::VsGraph>> {
        let mut raw = ptr::null_mut();
        // SAFETY: raw is a valid out-pointer.
        check(unsafe { ffi::vs_graph_new(&mut raw) })?;
        let graph = NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null graph"))?;
        self.shared.graphs.borrow_mut().push(graph);
        Ok(graph)
    }
}

/// A captured graph, ready for [`Graph::replay`]. Its share of the pool is
/// freed with the pool, not when it is dropped.
pub struct Graph {
    ptr: NonNull<ffi::VsGraph>,
    /// Tensors from outside the pool that the graph reads or writes.
    external: Vec<Tensor>,
    _pool: Rc<PoolShared>,
}

impl Graph {
    /// `CUDAGraph.replay()`: launches the recorded work on the current stream
    /// of the graph's device and returns without waiting for it.
    pub fn replay(&self) -> Result<()> {
        // SAFETY: the pool keeps the graph handle live; the shim refuses a
        // graph without a finished capture.
        check(unsafe { ffi::vs_graph_replay(self.ptr.as_ptr()) })
    }
}

impl fmt::Debug for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("external", &self.external.len())
            .finish_non_exhaustive()
    }
}
