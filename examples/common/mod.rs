use std::time::Duration;

#[derive(Debug)]
pub(super) struct BenchmarkStats {
    pub(super) min: Duration,
    pub(super) max: Duration,
    pub(super) mean: Duration,
    pub(super) median: Duration,
}

pub(super) fn calculate_stats(samples: &[Duration]) -> Option<BenchmarkStats> {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let min = *sorted.first()?;
    let max = sorted[sorted.len() - 1];

    let total_nanos: u128 = samples.iter().map(Duration::as_nanos).sum();
    let mean = Duration::from_nanos_u128(total_nanos / samples.len() as u128);

    let lower_middle = sorted[(sorted.len() - 1) / 2];
    let upper_middle = sorted[sorted.len() / 2];
    let median = lower_middle + (upper_middle - lower_middle) / 2;

    Some(BenchmarkStats {
        min,
        max,
        mean,
        median,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculates_stats_for_nonempty_samples() {
        let cases: [(&[u64], [u64; 4]); 4] = [
            (&[10, 20, 30], [10, 30, 20, 20]),
            (&[10, 20, 30, 40], [10, 40, 25, 25]),
            (&[10, 10, 1000], [10, 1000, 340, 10]),
            (&[42], [42, 42, 42, 42]),
        ];

        for (micros, expected) in cases {
            let samples: Vec<_> = micros.iter().copied().map(Duration::from_micros).collect();
            let stats = calculate_stats(&samples).expect("nonempty samples");
            let [min, max, mean, median] = expected.map(Duration::from_micros);
            assert_eq!(stats.min, min, "minimum for {micros:?}");
            assert_eq!(stats.max, max, "maximum for {micros:?}");
            assert_eq!(stats.mean, mean, "mean for {micros:?}");
            assert_eq!(stats.median, median, "median for {micros:?}");
        }
    }

    #[test]
    fn returns_none_for_empty_samples() {
        assert!(calculate_stats(&[]).is_none());
    }
}
