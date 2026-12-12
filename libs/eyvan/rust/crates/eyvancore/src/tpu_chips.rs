// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pure TPU chip allocation logic matching `eyvan.domain.tpu_chips`.

use rustc_hash::FxHashSet;

/// Chip pairs one process can hold on a 4-chip host, best-first for picking:
/// the two pairs that leave the other pair whole come first.
pub const RING_PAIRS_4: [(i64, i64); 4] = [(0, 1), (2, 3), (1, 2), (0, 3)];

/// Return the chip counts one allocation on a host of `chips_per_host` may have.
pub fn allowed_chip_counts(chips_per_host: i64) -> Vec<i64> {
    if chips_per_host == 4 {
        vec![1, 2, 4]
    } else if chips_per_host >= 1 {
        vec![1]
    } else {
        Vec::new()
    }
}

/// Return every host-local chip set of size `count` one process can hold, best-first.
fn blocks(count: i64, chips_per_host: i64) -> Vec<Vec<i64>> {
    if count == 1 && chips_per_host >= 1 {
        return (0..chips_per_host).map(|chip| vec![chip]).collect();
    }
    if count == chips_per_host && allowed_chip_counts(chips_per_host).contains(&count) {
        return vec![(0..chips_per_host).collect()];
    }
    if count == 2 && chips_per_host == 4 {
        return RING_PAIRS_4.iter().map(|&(a, b)| vec![a, b]).collect();
    }
    Vec::new()
}

/// Return why a chip request cannot be satisfied on this slice shape, or `None`.
pub fn chip_request_error(
    count: i64,
    indexes: Option<&[i64]>,
    total_chips: i64,
    chips_per_host: i64,
) -> Option<String> {
    if chips_per_host < 1 || total_chips < chips_per_host || total_chips % chips_per_host != 0 {
        return Some(format!(
            "the slice shape ({total_chips} chips, {chips_per_host} per host) is not divisible into hosts"
        ));
    }
    let allowed = allowed_chip_counts(chips_per_host);
    if !allowed.contains(&count) {
        let allowed_str = allowed
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Some(format!(
            "chips must be one of {allowed_str} on a host with {chips_per_host} chips"
        ));
    }
    let indexes = indexes?;
    if indexes.len() as i64 != count {
        return Some("chips must equal the number of chips_indexes".to_string());
    }
    if let Some(&bad) = indexes
        .iter()
        .find(|&&index| index >= total_chips || index < 0)
    {
        return Some(format!(
            "chip index {bad} is outside this slice's chips 0..{}",
            total_chips - 1
        ));
    }
    let mut hosts = FxHashSet::default();
    for &index in indexes {
        hosts.insert(index.div_euclid(chips_per_host));
    }
    if hosts.len() != 1 {
        return Some(
            "chips_indexes must all be on one host (host = index // chips_per_host)".to_string(),
        );
    }
    let host = *hosts.iter().next().expect("single host");
    let mut local: Vec<i64> = indexes
        .iter()
        .map(|&index| index - host * chips_per_host)
        .collect();
    local.sort_unstable();
    if !blocks(count, chips_per_host).contains(&local) {
        let mut sorted_indexes = indexes.to_vec();
        sorted_indexes.sort_unstable();
        let pairs = RING_PAIRS_4
            .iter()
            .map(|(a, b)| format!("{{{a},{b}}}"))
            .collect::<Vec<_>>()
            .join(", ");
        return Some(format!(
            "chips {sorted_indexes:?} are not neighbours on their host; a pair must be one of {pairs} (host-local), because libtpu refuses diagonal pairs"
        ));
    }
    None
}

/// Return the chips to grant, or `None` when the request must wait.
pub fn pick_chips(
    free: &FxHashSet<i64>,
    count: i64,
    indexes: Option<&[i64]>,
    total_chips: i64,
    chips_per_host: i64,
) -> Option<Vec<i64>> {
    if chip_request_error(count, indexes, total_chips, chips_per_host).is_some() {
        return None;
    }
    if let Some(indexes) = indexes {
        let mut wanted = indexes.to_vec();
        wanted.sort_unstable();
        return if wanted.iter().all(|index| free.contains(index)) {
            Some(wanted)
        } else {
            None
        };
    }
    let candidate_blocks = blocks(count, chips_per_host);
    for host in 0..(total_chips / chips_per_host) {
        let base = host * chips_per_host;
        for block in &candidate_blocks {
            let chips: Vec<i64> = block.iter().map(|&chip| base + chip).collect();
            if chips.iter().all(|chip| free.contains(chip)) {
                return Some(chips);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: impl IntoIterator<Item = i64>) -> FxHashSet<i64> {
        items.into_iter().collect()
    }

    #[test]
    fn aligned_blocks_and_ring_pairs() {
        assert_eq!(allowed_chip_counts(4), vec![1, 2, 4]);
        assert_eq!(allowed_chip_counts(8), vec![1]);
        assert_eq!(allowed_chip_counts(0), Vec::<i64>::new());

        let everything = set(0..8);
        assert_eq!(pick_chips(&everything, 1, None, 8, 4), Some(vec![0]));
        let without_0 = set(1..8);
        assert_eq!(pick_chips(&without_0, 2, None, 8, 4), Some(vec![2, 3]));
        assert_eq!(
            pick_chips(&without_0, 4, None, 8, 4),
            Some(vec![4, 5, 6, 7])
        );
        assert_eq!(
            pick_chips(&everything, 2, Some(&[2, 1]), 8, 4),
            Some(vec![1, 2])
        );
        let without_2 = set([0, 1, 3, 4, 5, 6, 7]);
        assert_eq!(pick_chips(&without_2, 2, Some(&[1, 2]), 8, 4), None);

        // Diagonals refused
        assert!(chip_request_error(2, Some(&[0, 2]), 8, 4)
            .unwrap()
            .contains("neighbours"));
        assert!(chip_request_error(2, Some(&[1, 3]), 8, 4)
            .unwrap()
            .contains("neighbours"));
        assert_eq!(
            pick_chips(&set([0, 2, 5, 6]), 2, None, 8, 4),
            Some(vec![5, 6])
        );
        assert_eq!(pick_chips(&set([0, 2]), 2, None, 4, 4), None);
        assert_eq!(pick_chips(&set([1, 2]), 2, None, 4, 4), Some(vec![1, 2]));
    }
}
