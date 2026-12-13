#[path = "../examples/candle_tensors.rs"]
mod candle_tensors;

fn main() -> candle_core::Result<()> {
    candle_tensors::main()
}
