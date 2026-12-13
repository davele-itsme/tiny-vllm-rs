use std::time::{Duration, Instant};

use candle_core::{Device, Result, Tensor};

const WARMUP_ITERATIONS: usize = 10;
const BENCHMARK_ITERATIONS: usize = 30;

#[derive(Debug)]
struct BenchmarkStats {
    min: Duration,
    max: Duration,
    mean: Duration,
    median: Duration,
}

#[derive(Debug)]
struct BenchmarkResult {
    element_count: usize,
    unsynchronized: BenchmarkStats,
    synchronized: BenchmarkStats,
    with_readback: BenchmarkStats,
}

fn calculate_stats(samples: &[Duration]) -> Option<BenchmarkStats> {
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

fn benchmark_vector_addition(device: &Device, element_count: usize) -> Result<BenchmarkResult> {
    let left = Tensor::full(1.0f32, element_count, device)?;
    let right = Tensor::full(2.0f32, element_count, device)?;

    let mut unsynchronized = Vec::with_capacity(BENCHMARK_ITERATIONS);
    let mut synchronized = Vec::with_capacity(BENCHMARK_ITERATIONS);
    let mut with_readback = Vec::with_capacity(BENCHMARK_ITERATIONS);

    for _ in 0..WARMUP_ITERATIONS {
        left.add(&right)?;
    }
    device.synchronize()?;

    for _ in 0..BENCHMARK_ITERATIONS {
        device.synchronize()?;
        let start = Instant::now();
        let sum = left.add(&right)?;
        let elapsed = start.elapsed();
        device.synchronize()?;

        drop(sum);
        unsynchronized.push(elapsed);
    }

    for _ in 0..BENCHMARK_ITERATIONS {
        device.synchronize()?;
        let start = Instant::now();
        let sum = left.add(&right)?;
        device.synchronize()?;
        let elapsed = start.elapsed();

        drop(sum);
        synchronized.push(elapsed);
    }

    for _ in 0..BENCHMARK_ITERATIONS {
        device.synchronize()?;
        let start = Instant::now();
        let sum = left.add(&right)?;
        let values = sum.to_vec1::<f32>()?;
        let elapsed = start.elapsed();

        if !values.iter().all(|&value| value == 3.0) {
            candle_core::bail!(
                "vector addition produced an incorrect result for {element_count} elements"
            );
        }

        with_readback.push(elapsed);
    }

    Ok(BenchmarkResult {
        element_count,
        unsynchronized: calculate_stats(&unsynchronized).expect("benchmark collects samples"),
        synchronized: calculate_stats(&synchronized).expect("benchmark collects samples"),
        with_readback: calculate_stats(&with_readback).expect("benchmark collects samples"),
    })
}

fn print_result(device: &Device, result: &BenchmarkResult) {
    println!("{device:?}, {} elements (µs)", result.element_count);
    println!(
        "  {:<15} {:>12} {:>12} {:>12} {:>12}",
        "Variant", "Min", "Max", "Mean", "Median"
    );
    for (label, stats) in [
        ("Unsynchronized", &result.unsynchronized),
        ("Synchronized", &result.synchronized),
        ("With readback", &result.with_readback),
    ] {
        println!(
            "  {label:<15} {:>12.2} {:>12.2} {:>12.2} {:>12.2}",
            stats.min.as_secs_f64() * 1_000_000.0,
            stats.max.as_secs_f64() * 1_000_000.0,
            stats.mean.as_secs_f64() * 1_000_000.0,
            stats.median.as_secs_f64() * 1_000_000.0
        );
    }
}

fn main() -> Result<()> {
    const ELEMENT_COUNTS: [usize; 4] = [1_000, 100_000, 1_000_000, 10_000_000];

    let cpu = Device::Cpu;
    let metal = Device::new_metal(0)?;

    for device in [&cpu, &metal] {
        for element_count in ELEMENT_COUNTS {
            let result = benchmark_vector_addition(device, element_count)?;
            print_result(device, &result);
        }
    }

    Ok(())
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
