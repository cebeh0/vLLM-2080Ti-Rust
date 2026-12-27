// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The cards of the machine, from `nvidia-smi`.

use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    /// As nvidia-smi counts, which is the order on the PCI bus.
    pub index: u32,
    pub uuid: String,
    pub compute_capability: String,
    pub name: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cards {
    pub cards: Vec<Card>,
    /// `nvidia-smi topo -p2p r` and `... w`: what each card's direct reads
    /// and writes of each other are, `OK` if they work.
    peers: Vec<Vec<Vec<String>>>,
}

impl Cards {
    /// Asks nvidia-smi.
    pub fn of_this_machine() -> Result<Self, String> {
        let ask = |args: &[&str]| -> Result<String, String> {
            let done = Command::new("nvidia-smi")
                .args(args)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("nvidia-smi: {e}"))?;
            if !done.status.success() {
                let said = [done.stdout, done.stderr].concat();
                let said = String::from_utf8_lossy(&said).trim().to_owned();
                return Err(format!("nvidia-smi {}: {said}", args.join(" ")));
            }
            Ok(String::from_utf8_lossy(&done.stdout).into_owned())
        };
        let list = ask(&[
            "--query-gpu=index,uuid,compute_cap,name",
            "--format=csv,noheader",
        ])?;
        // Without the tables the cards count as not connected.
        let peers = ["r", "w"].map(|way| ask(&["topo", "-p2p", way]).unwrap_or_default());
        Self::parse(&list, &peers)
    }

    /// Reads nvidia-smi's list and its tables of direct reads and writes.
    pub fn parse(list: &str, peers: &[String; 2]) -> Result<Self, String> {
        let mut cards = Vec::new();
        for line in list.lines().filter(|line| !line.trim().is_empty()) {
            let mut fields = line.splitn(4, ',').map(|field| field.trim().to_owned());
            let mut next = || fields.next().ok_or_else(|| format!("nvidia-smi: {line:?}"));
            let index = next()?;
            cards.push(Card {
                index: index.parse().map_err(|_| format!("nvidia-smi: {line:?}"))?,
                uuid: next()?,
                compute_capability: next()?,
                name: next()?,
            });
        }
        Ok(Self {
            cards,
            peers: peers.iter().map(|text| table(text)).collect(),
        })
    }

    /// What other programs hold of the cards' memory now, in MiB: index and
    /// amount of each card with more than a driver needs.
    pub fn in_use(cards: &[Card]) -> Vec<(u32, u64)> {
        let mut command = Command::new("nvidia-smi");
        command.args([
            "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ]);
        let said = command.stdin(Stdio::null()).output();
        let said = said.map(|done| done.stdout).unwrap_or_default();
        in_use(cards, &String::from_utf8_lossy(&said))
    }

    pub fn get(&self, index: u32) -> Option<&Card> {
        self.cards.iter().find(|card| card.index == index)
    }

    /// Whether two cards read and write each other's memory directly, in
    /// both directions.
    pub fn connected(&self, a: u32, b: u32) -> bool {
        self.peers.len() == 2
            && self.peers.iter().all(|table| {
                [(a, b), (b, a)].into_iter().all(|(from, to)| {
                    let row = table.get(from as usize);
                    row.and_then(|row| row.get(to as usize))
                        .is_some_and(|cell| cell == "OK")
                })
            })
    }
}

fn in_use(cards: &[Card], list: &str) -> Vec<(u32, u64)> {
    let lines = list.lines().filter_map(|line| line.split_once(','));
    let used = lines.filter_map(|(uuid, mib)| {
        let card = cards.iter().find(|card| card.uuid == uuid.trim())?;
        let mib = mib.trim().parse().ok()?;
        (mib > 64).then_some((card.index, mib))
    });
    used.collect()
}

/// The cells of a table of `nvidia-smi topo`, a row per card. The program
/// underlines the head of the table even in a pipe.
fn table(text: &str) -> Vec<Vec<String>> {
    let rows = text.lines().map(|line| {
        let mut cells = line.split_whitespace().map(str::to_owned);
        (cells.next().unwrap_or_default(), cells)
    });
    let mut table = Vec::new();
    for (head, cells) in rows {
        // `GPU0 X OK`; the line with the heads has more GPUs after the first.
        let cells: Vec<String> = cells.collect();
        if head == format!("GPU{}", table.len()) && cells.iter().any(|cell| cell == "X") {
            table.push(cells);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_nvidia_smi_prints() {
        let list = "0, GPU-a, 7.5, NVIDIA GeForce RTX 2080 Ti\n1, GPU-b, 7.5, NVIDIA GeForce RTX 2080 Ti\n";
        let peers = "\u{1b}[4m \tGPU0\tGPU1\t\u{1b}[0m\n GPU0\tX\tOK\t\n GPU1\tOK\tX\t\n\nLegend:\n  X    = Self\n  OK   = Status Ok\n";
        let cards = Cards::parse(list, &[peers.into(), peers.into()]).unwrap();
        assert_eq!(cards.get(1).unwrap().uuid, "GPU-b");
        assert!(cards.connected(0, 1));
        assert!(!cards.connected(0, 2));
        let none = peers.replace("X\tOK", "X\tNS");
        let cards = Cards::parse(list, &[peers.into(), none]).unwrap();
        assert!(!cards.connected(0, 1));
        let cards = Cards::parse(list, &[String::new(), String::new()]).unwrap();
        assert!(!cards.connected(0, 1));
        assert!(Cards::parse("0, GPU-a", &[String::new(), String::new()]).is_err());
        let used = "GPU-b, 1200\nGPU-a, 11\nGPU-c, 9000\n";
        assert_eq!(in_use(&cards.cards, used), [(1, 1200)]);
    }
}
