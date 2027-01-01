<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings of the check with damaged input

On 2027-01-01 everything in the port that reads foreign data was given random and damaged input: requests, tool calls, chat templates, images, image addresses, checkpoints, and the running server as a whole. The `unsafe` code was gone through with a checklist as well. Both had been noted as missing in [PHASE-PLAN](PHASE-PLAN.md), "Later – more checks of the code".

**Result:** nine errors, all fixed. One of them matters: a single request could end the whole server (section 4). The original has it too. The others give a wrong error text, a refusal where the original answers, or concern files and sizes that do not occur by accident. No input made the port read or write memory it does not own.

## 1. How it was done

- **Overflow checks and debug assertions on.** The release build normally computes on after an overflow. For these runs every overflow, every wrong index and every failed assertion ends the case and is reported.
- **Damaged, not only random.** Purely random bytes are refused at the first character. The generator therefore takes valid input, mostly from the recordings of the original, and changes it: bytes flipped, pieces cut out, doubled or swapped, numbers replaced by limits, fields of a wrong type, odd characters, deep nesting.
- **Every case has a number** and can be repeated alone. A case that takes longer than 60 seconds ends the run.
- **Two questions.** Does the port survive (section 2)? And does it say the same as the original (section 3)?

No tools were downloaded for it. The generator is [`damage.rs`](../../rust/crates/vllm-text/tests/common/damage.rs), and the tests are the files `tests/damaged.rs` of `vllm-text`, `vllm-media`, `vllm-loader` and `vllm-server`. They run with all other tests for about a second each; how to run them longer is in [`rust/README.md`](../../rust/README.md#damaged-input).

## 2. Does the port survive?

The longest run of each test, with one seed. "Refused" and "answered" are both fine; what counts is that nothing panics, hangs or overflows.

| Input | Cases | Errors found |
|---|---|---|
| JSON as Python reads and writes it | 34.9 million | none |
| Text to tokens and back | 6.3 million | none |
| Text of answers: stop strings, streams, log probabilities | 3.2 million | an overflow, section 5 |
| Answers of the model: reasoning and tool calls, in one piece and as a stream | 1.4 million | none |
| Image files: PNG, JPEG, WebP, GIF, BMP | 28.6 million, 6.1 million of them read | none |
| Image addresses | 204 million | none |
| Answers of the servers that images come from | 1.2 million | none |
| Checkpoints: index, header of the files, shapes, offsets | 0.8 million | an endless loop, section 5 |
| Requests to the server with a stand-in for the engine | 1.8 million, 0.2 million of them answered | none; with another seed the repetition detection, section 5 |

The slowest cases were looked at:

- **A chat answered 8,678 times** (`n`) took 6.6 seconds, 0.7 ms for each answer. The original sets the same upper limit for `n`, 16,384.
- **Long answers with a tool call that never ends:** with `continuous_usage_stats` the port reads the whole answer again after every piece, as the original does, to count the tokens of the reasoning. 7,662 tokens took 3 seconds all together. Left as it is.

## 3. Does it say the same as the original?

The scripts that record the original's behavior draw their random cases from a fixed seed. They now take the seed from `GOLDEN_SEED`. With 30 new seeds the original (v0.3.5-post8, whose server the port was built after) read new damaged input, and the port had to agree with it on every case: accepted or refused, the status, the text of the error, the request as the engine gets it, the pixels.

| Input | Cases per seed | 30 seeds |
|---|---|---|
| Requests for chats, completions, tokens | 26,390 | 791,700 |
| Damaged image files | 14,558 | 436,740 |
| Image addresses | 4,716 | 141,480 |

Four differences were errors of the port (section 5). Requests whose error text quotes half a surrogate pair are left out, a known deviation ([FINDINGS-PHASE5](FINDINGS-PHASE5.md) §13.5). With one of the seeds the texts, answers, tool calls and chat templates of both models were compared too: all equal.

## 4. One request ends the server

The sampler has room for a fixed number of entries per request: 1,024 allowed tokens, 1,024 tokens with a bias, 128 stop tokens if there is a minimum length, and 1,024 tokens in all forbidden words together. The original checks these limits only in the process that computes, after the request has been accepted. An error there counts as an error of the engine, and the engine ends.

The port had taken that over, limits, texts and all. The running server ended after some thousand random requests, at a list of forbidden words that was too long. Nothing had to be damaged for it: each of the four lists ends the server if it is one entry too long.

- **The original does the same.** v0.3.8 and v0.3.10 were each started four times with Muse Glimmer, and got one such request each time. Each time the client got HTTP 500, and the server was gone. No other request is needed, and nobody has to be signed in unless an API key is set. A fix is proposed to the original in [weicj/vLLM-2080Ti-Definitive#412](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/412), with weicj's consent.
- **The port now refuses such a request** with HTTP 400 before it reaches the engine, with the text of the original's sampler, for example `Too many allowed token IDs: 1025. The max size is 1024.` This is a deliberate deviation from the original. Requests within the limits are answered as before.
- **It stays checked:** the random requests now contain lists around these limits, and the stand-in for the engine checks every accepted request the way the computing process would. 1.1 million requests passed.
- **vLLM itself,** on which the original is based, has changed this in part. Its main branch of 2027-01-01 checks the forbidden words and the number of stop tokens early. For allowed tokens and for the bias no early check was found in its code. This was read, not tried. The mistake is known there: [vllm-project/vllm#55164](https://github.com/vllm-project/vllm/pull/55164) and [vllm-project/vllm#73013](https://github.com/vllm-project/vllm/pull/73013) describe and fix it, and neither was merged by then.

Token numbers outside the vocabulary, for which vLLM has published security notices, are refused by the port and by v0.3.8, and no tokenizer of the two models knows more tokens than its model.

## 5. The other errors

| Where | What happened | Now |
|---|---|---|
| Repetition detection | `min_count` below 0 together with `max_pattern_size` 0, which switches the detection off, gave HTTP 500 | answered as by the original |
| Log probabilities of completions | the largest possible number for `logprobs` overflowed when 1 was added | limited |
| Checkpoints | a tensor with the shape `[9223372036854775808, 0]` was copied in a loop that practically never ends | empty tensors return at once, sizes are checked |
| Image addresses | several dots at the end of the host name (`example.com..`) were looked up as they are; the original removes them | as the original |
| BMP | without any pixel data the port complained about too short rows, the original about a truncated file | as the original |
| JPEG | with a second frame header in the file the port said "truncated", the original "broken data stream" | as the original |
| Messages | with finished token numbers in the request (`prompt_token_ids`) and a part of a message whose `type` is no text, for example `null`, the port used the numbers; the original ignores them, as with images | as the original |
| Errors of NCCL | two functions of the C++ layer selected the card outside the block that turns C++ errors into Rust errors; an error there would have ended the process without a message | inside the block |

## 6. The running server

The server with real cards, the kernels of the port and the overflow checks on got, over real connections:

| | Muse Glimmer, NVFP4, one at a time, with drafts | Qwen4, four at a time, without drafts | Qwen4, three at a time, with drafts |
|---|---|---|---|
| 30,000 broken HTTP requests of 22 kinds: cut off, wrong lengths, odd headers, TLS, HTTP/2, several at once | no crash, no odd answer | the same | the same |
| 3,000 silent connections, 400 of them sending one byte at a time | `/health` within 4 ms, a short chat within 61 ms | 1 ms, 67 ms | 1 ms, 67 ms |
| 400 clients that leave in the middle | the engine is idle at once | idle after 0.2 s | idle at once |
| 12 clients that ask for 2,500 tokens and never read them | other requests go on; idle 0.2 s after they leave | all written, kept until they leave | the same |
| Random requests, 24 at a time | 5,000 | 12,000 | 12,000 |
| The answers afterwards | the same as before | the same | the same |
| Memory of rank 0, before and after | 1,841 and 1,924 MB | 1,394 and 1,602 MB | 1,655 and 2,073 MB |

**Does the memory go on growing?** The third server was started anew for this and got the same 4,000 random requests five times, and then three times 30,000 broken ones. Resident memory in MB:

| After | Rank 0 | Rank 1 |
|---|---:|---:|
| the start | 1,661 | 1,617 |
| 4,000 requests | 2,011 | 1,950 |
| 8,000 | 2,016 | 1,953 |
| 12,000 | 2,021 | 1,955 |
| 16,000 | 2,026 | 1,958 |
| 20,000 | 2,029 | 1,958 |
| and 90,000 broken HTTP requests | 2,029 | 1,958 |

So nearly all of the growth belongs to the first round. What it consists of was not looked into. Afterwards it is 3 to 5 MB per 4,000 requests, about 1 kB each, and the numbers of open files and threads stay the same. Whether these last MB would stop as well, 20,000 requests do not show.

- The remaining answers with HTTP 500 carry texts like `'function'` or `'str' object has no attribute 'get'`. They are errors of Python that the original gives for the same request, and the port repeats them on purpose.
- The first run, before the correction of section 4, is the one in which the server ended.
- With `--disable-log-stats` the numbers of the engine are missing in `/metrics`; `/dashboard/data` has them.

## 7. The `unsafe` code

[rustoria](https://github.com/uswuth/rustoria)'s checklist for unsafe code was gone through for `vllm-sys`, the only crate that has any: pointers, layout, aliasing and lifetimes, `Send` and `Sync`, uninitialized memory, the border to C++, integer sizes, threads. Three things it does not ask for were added: the order in which things are freed across the border, the types of functions loaded at run time, and the conversions between the integer sizes of the two languages.

- **All 125 functions and 9 structures** declared in Rust were compared with the C++ header by a script: names, arguments, results and fields agree.
- **Every function of the C++ layer** was read. All check null pointers, sizes, devices and the number of arguments, and turn C++ errors into Rust errors. The two exceptions are in section 5.
- **No other crate contains `unsafe`,** and now none can: `#![forbid(unsafe_code)]` stands in each of them and in all programs.

## 8. What this does not cover

- **Errors that give a wrong answer without a crash,** where the original was not asked. Section 3 covers requests, images and addresses, and the texts with one seed.
- **Foreign packages and libraries:** libtorch, NVIDIA's libraries, and the crates for HTTP and TLS are only tried as part of the whole.
- **Races between threads.** The server ran under load, but no tool looked for races. Miri, which does, cannot run code with a graphics card.
- **Whether the tests notice errors** put into the code on purpose. That was done by hand for 1,293 changes in Phase 5 ([FINDINGS-PHASE5](FINDINGS-PHASE5.md)), and not repeated here.
- **The kernels on the card** under NVIDIA's compute-sanitizer.
- **Protection against a flood of requests.** The server has no limit per client. Like the original it belongs behind something that has one if strangers can reach it.
