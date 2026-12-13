use super::layout::{calculate_storage_index, calculate_strides};

pub struct SimpleTensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl SimpleTensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        if data.len() != shape.iter().product::<usize>() {
            panic!("Shape and data don't match");
        }
        let strides = calculate_strides(&shape);

        Self {
            data,
            shape,
            strides,
        }
    }

    pub fn get(&self, coordinates: &[usize]) -> f32 {
        if self.shape.len() != coordinates.len() {
            panic!("Coordinates dimensions don't match the tensor");
        }

        if coordinates
            .iter()
            .zip(self.shape.iter())
            .any(|(coordinate, dimension)| coordinate >= dimension)
        {
            panic!("Coordinate out of bounds");
        }

        let index = calculate_storage_index(coordinates, &self.strides, 0);
        self.data[index]
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_tensor_indexing() {
        let tensor = SimpleTensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);

        assert_eq!(tensor.get(&[0, 0]), 1.0);
        assert_eq!(tensor.get(&[0, 2]), 3.0);
        assert_eq!(tensor.get(&[1, 0]), 4.0);
        assert_eq!(tensor.get(&[1, 2]), 6.0);

        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.strides(), &[3, 1]);
    }

    #[test]
    fn test_scalar_tensor() {
        let tensor = SimpleTensor::new(vec![42.0], vec![]);

        assert_eq!(tensor.get(&[]), 42.0);
        assert!(tensor.shape().is_empty());
        assert!(tensor.strides().is_empty());
    }

    #[test]
    #[should_panic]
    fn test_invalid_shape() {
        SimpleTensor::new(vec![1., 2., 3.], vec![2, 3]);
    }

    #[test]
    #[should_panic]
    fn test_invalid_coordinate() {
        let tensor = SimpleTensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);

        tensor.get(&[0, 3]);
    }
}
