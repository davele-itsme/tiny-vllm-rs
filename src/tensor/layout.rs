pub(super) fn calculate_strides(shape: &[usize]) -> Vec<usize> {
    let mut output = vec![1; shape.len()];

    for i in (0..shape.len().saturating_sub(1)).rev() {
        output[i] = output[i + 1] * shape[i + 1];
    }

    output
}

pub(super) fn calculate_storage_index(
    coordinates: &[usize],
    strides: &[usize],
    offset: usize,
) -> usize {
    if coordinates.len() != strides.len() {
        panic!("Dimensions of coordinate and stride need to match.");
    }

    let index: usize = (0..coordinates.len())
        .map(|i| coordinates[i] * strides[i])
        .sum();
    index + offset
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_strides() {
        assert_eq!(calculate_strides(&[]), Vec::<usize>::new());

        assert_eq!(calculate_strides(&[6]), vec![1]);

        assert_eq!(calculate_strides(&[2, 3]), vec![3, 1]);

        assert_eq!(calculate_strides(&[2, 3, 4]), vec![12, 4, 1]);

        assert_eq!(calculate_strides(&[2, 8, 32, 64]), vec![16384, 2048, 64, 1]);
    }
}
