# Finetuning Tests

This directory contains comprehensive unit and integration tests for the QEfficient finetuning system.

## Overview

The test suite covers all major components of the finetuning system:

- **Core Components**: Component registry, config manager, models, trainers, callbacks, hooks
- **Components**: Optimizers, schedulers, datasets, loss functions, metrics, data collators
- **Utilities**: Training utilities, dataset utilities, device mapping, helpers, logging, parsing, config utilities
- **Integration**: Complete training workflows, model convergence, batch shapes, PEFT loading

## Test Structure

```
tests/finetune/
├── test_core_components.py    # Core system components
├── test_components.py         # Individual components (optimizers, datasets, etc.)
├── test_utils.py              # Utility functions
├── test_integration.py        # Integration tests
├── conftest.py                # Pytest configuration and fixtures
├── run_tests.py               # Test runner script
└── README.md                  # This file
```

## Test Categories

### Unit Tests

- **Core Components** (`test_core_components.py`)
  - Component registry registration and retrieval
  - Config manager loading and validation
  - Model factory and model classes
  - Callback system (checkpoint, convergence, logging)
  - Hook system (gradient clipping, memory management, etc.)
  - Trainer factory and specialized trainers

- **Components** (`test_components.py`)
  - Optimizers (Adam, AdamW, SGD, RMSprop, Adagrad)
  - Schedulers (StepLR, CosineAnnealing, Exponential, ReduceLROnPlateau)
  - Datasets (Text, Classification, Generation, Custom)
  - Loss functions (CrossEntropy, Focal, LabelSmoothing, DPO, KD)
  - Metrics (Accuracy, Perplexity, BLEU, ROUGE)
  - Data collators (Text, Classification, Generation)
  - Batch shape validation
  - PEFT loading and configuration

- **Utilities** (`test_utils.py`)
  - Training utilities (device setup, distributed training, mixed precision)
  - Dataset utilities (dataloader creation, preprocessing, tokenization)
  - Device mapping and optimization
  - Helper functions (enums, rank checking, model size calculation)
  - Logging utilities
  - Argument parsing and validation
  - Configuration utilities

### Integration Tests

- **Complete Training Workflows** (`test_integration.py`)
  - SFT (Supervised Fine-Tuning) training
  - DPO (Direct Preference Optimization) training
  - KD (Knowledge Distillation) training
  - Model convergence validation
  - Batch shape consistency
  - Optimizer and scheduler step consistency
  - Memory cleanup and management
  - Checkpoint saving and loading
  - Metric computation accuracy

## Running Tests

### Prerequisites

Install required packages:

```bash
pip install pytest pytest-cov pytest-html pytest-xdist
pip install torch transformers datasets
pip install numpy pandas scikit-learn
```

### Using the Test Runner

The `run_tests.py` script provides a convenient way to run different types of tests:

```bash
# Run all tests
python tests/finetune/run_tests.py

# Run only unit tests
python tests/finetune/run_tests.py --test-type unit

# Run only integration tests
python tests/finetune/run_tests.py --test-type integration

# Run with verbose output
python tests/finetune/run_tests.py -v

# Run with coverage report
python tests/finetune/run_tests.py --coverage

# Run specific test file
python tests/finetune/run_tests.py --test-file test_core_components.py

# Run tests with specific markers
python tests/finetune/run_tests.py --markers "slow and not gpu"

# Check test environment
python tests/finetune/run_tests.py --check-env

# Generate test report
python tests/finetune/run_tests.py --report
```

### Using Pytest Directly

```bash
# Run all tests
pytest tests/finetune/

# Run specific test file
pytest tests/finetune/test_core_components.py

# Run tests with markers
pytest tests/finetune/ -m "unit"
pytest tests/finetune/ -m "integration"
pytest tests/finetune/ -m "slow"
pytest tests/finetune/ -m "cpu"

# Run with coverage
pytest tests/finetune/ --cov=QEfficient.finetune --cov-report=html

# Run in parallel
pytest tests/finetune/ -n 4

# Run with verbose output
pytest tests/finetune/ -v
```

## Test Markers

The tests use pytest markers for categorization:

- `unit`: Unit tests for individual components
- `integration`: Integration tests for complete workflows
- `slow`: Tests that take longer to run
- `gpu`: Tests that require GPU
- `cpu`: Tests that run on CPU only

## Test Fixtures

The `conftest.py` file provides common fixtures:

- `temp_dir`: Temporary directory for test outputs
- `component_registry`: Pre-configured component registry
- `mock_model`: Mock neural network model
- `mock_tokenizer`: Mock tokenizer
- `test_dataset`: Sample dataset for testing
- `test_config`: Sample configuration
- `mock_training_batch`: Mock training batch
- `mock_eval_batch`: Mock evaluation batch
- `mock_optimizer`: Mock optimizer
- `mock_scheduler`: Mock scheduler
- `mock_loss_function`: Mock loss function
- `mock_metric`: Mock metric
- `mock_data_collator`: Mock data collator

## Reference Values

Integration tests compare results against expected ranges:

- **Train Loss**: 0.5 - 10.0
- **Eval Loss**: 0.5 - 10.0
- **Accuracy**: 0.0 - 1.0
- **Perplexity**: 1.0 - 100.0
- **Learning Rate**: 1e-6 - 1.0
- **Gradient Norm**: 0.0 - 10.0

These ranges are based on typical values for the mock models and datasets used in testing.

## Test Utilities

The test suite includes utility functions for common assertions:

- `assert_tensor_equal()`: Check tensor equality
- `assert_metric_in_range()`: Check metric values are in expected range
- `assert_loss_decreases()`: Check that loss decreases over time
- `assert_model_parameters_changed()`: Check that model parameters changed after training
- `create_mock_batch()`: Create mock batches for testing
- `create_mock_dataloader()`: Create mock dataloaders
- `run_training_step()`: Run a single training step
- `run_evaluation_step()`: Run a single evaluation step

## Coverage

The test suite aims for high coverage of:

- **Core Components**: 90%+
- **Components**: 85%+
- **Utilities**: 80%+
- **Integration**: 75%+

Run coverage reports to see current coverage:

```bash
pytest tests/finetune/ --cov=QEfficient.finetune --cov-report=html --cov-report=term
```

## Continuous Integration

These tests are designed to run in CI/CD pipelines:

- Fast unit tests for quick feedback
- Comprehensive integration tests for validation
- GPU and CPU test variants
- Coverage reporting
- Test result reporting

## Debugging Tests

To debug failing tests:

1. Run with verbose output: `pytest -v`
2. Run specific test: `pytest tests/finetune/test_file.py::test_function -v`
3. Use pytest's `--pdb` flag for debugging
4. Check test logs and temporary files

## Adding New Tests

When adding new tests:

1. Follow the existing naming convention
2. Use appropriate markers
3. Add fixtures to `conftest.py` if needed
4. Include both positive and negative test cases
5. Add integration tests for new features
6. Update this README if needed

## Performance Considerations

- Unit tests should run quickly (< 1 second each)
- Integration tests may take longer but should be reasonable
- Use `@pytest.mark.slow` for tests that take > 10 seconds
- Mock expensive operations (model loading, file I/O)
- Use small datasets and models for testing

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure all dependencies are installed
2. **CUDA Errors**: Use `@pytest.mark.cpu` for CPU-only tests
3. **File Permission Errors**: Check temporary directory permissions
4. **Memory Issues**: Reduce batch sizes in test configurations

### Environment Setup

```bash
# Create virtual environment
python -m venv test_env
source test_env/bin/activate  # Linux/Mac
# or
test_env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
pip install pytest pytest-cov pytest-html pytest-xdist

# Run tests
python tests/finetune/run_tests.py --check-env
python tests/finetune/run_tests.py
```

## Contributing

When contributing to the test suite:

1. Follow the existing patterns and conventions
2. Add tests for new features
3. Update tests when modifying existing functionality
4. Ensure all tests pass before submitting
5. Add appropriate documentation
6. Consider performance impact of new tests 