#!/usr/bin/env python3
"""
Test runner script for finetuning tests.
"""

import os
import sys
import argparse
import subprocess
import pytest
from pathlib import Path


def run_unit_tests(verbose=False, coverage=False):
    """Run unit tests."""
    print("Running unit tests...")
    
    test_files = [
        "test_core_components.py",
        "test_components.py",
        "test_utils.py"
    ]
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=QEfficient.finetune", "--cov-report=html", "--cov-report=term"])
    
    cmd.extend([f"tests/finetune/{f}" for f in test_files])
    cmd.extend(["-m", "unit"])
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_integration_tests(verbose=False, coverage=False):
    """Run integration tests."""
    print("Running integration tests...")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=QEfficient.finetune", "--cov-report=html", "--cov-report=term"])
    
    cmd.append("tests/finetune/test_integration.py")
    cmd.extend(["-m", "integration"])
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_all_tests(verbose=False, coverage=False):
    """Run all tests."""
    print("Running all tests...")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=QEfficient.finetune", "--cov-report=html", "--cov-report=term"])
    
    cmd.append("tests/finetune/")
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_specific_test(test_file, verbose=False):
    """Run a specific test file."""
    print(f"Running test file: {test_file}")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    cmd.append(f"tests/finetune/{test_file}")
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_test_with_markers(markers, verbose=False, coverage=False):
    """Run tests with specific markers."""
    print(f"Running tests with markers: {markers}")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=QEfficient.finetune", "--cov-report=html", "--cov-report=term"])
    
    cmd.append("tests/finetune/")
    cmd.extend(["-m", markers])
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_performance_tests(verbose=False):
    """Run performance tests."""
    print("Running performance tests...")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    cmd.append("tests/finetune/test_integration.py")
    cmd.extend(["-m", "slow"])
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_gpu_tests(verbose=False):
    """Run GPU tests."""
    print("Running GPU tests...")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    cmd.append("tests/finetune/")
    cmd.extend(["-m", "gpu"])
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def run_cpu_tests(verbose=False):
    """Run CPU-only tests."""
    print("Running CPU-only tests...")
    
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    cmd.append("tests/finetune/")
    cmd.extend(["-m", "cpu"])
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def check_test_environment():
    """Check if the test environment is properly set up."""
    print("Checking test environment...")
    
    # Check if required packages are installed
    required_packages = [
        "torch",
        "pytest",
        "numpy",
        "pandas",
        "transformers",
        "datasets"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing required packages: {missing_packages}")
        print("Please install them using: pip install " + " ".join(missing_packages))
        return False
    
    # Check if test files exist
    test_files = [
        "test_core_components.py",
        "test_components.py",
        "test_utils.py",
        "test_integration.py",
        "conftest.py"
    ]
    
    missing_files = []
    for test_file in test_files:
        if not Path(f"tests/finetune/{test_file}").exists():
            missing_files.append(test_file)
    
    if missing_files:
        print(f"Missing test files: {missing_files}")
        return False
    
    print("Test environment is properly set up.")
    return True


def generate_test_report():
    """Generate a test report."""
    print("Generating test report...")
    
    cmd = [
        "python", "-m", "pytest",
        "tests/finetune/",
        "--junitxml=test-results.xml",
        "--html=test-report.html",
        "--self-contained-html"
    ]
    
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run finetuning tests")
    parser.add_argument(
        "--test-type",
        choices=["unit", "integration", "all", "performance", "gpu", "cpu"],
        default="all",
        help="Type of tests to run"
    )
    parser.add_argument(
        "--test-file",
        help="Specific test file to run"
    )
    parser.add_argument(
        "--markers",
        help="Run tests with specific markers (e.g., 'slow and not gpu')"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Generate coverage report"
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Check test environment"
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate test report"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel processes"
    )
    
    args = parser.parse_args()
    
    # Change to the project root directory
    project_root = Path(__file__).parent.parent.parent
    os.chdir(project_root)
    
    # Check environment if requested
    if args.check_env:
        if not check_test_environment():
            sys.exit(1)
        return
    
    # Generate report if requested
    if args.report:
        result = generate_test_report()
        sys.exit(result.returncode)
    
    # Run specific test file if provided
    if args.test_file:
        result = run_specific_test(args.test_file, args.verbose)
        sys.exit(result.returncode)
    
    # Run tests with specific markers if provided
    if args.markers:
        result = run_test_with_markers(args.markers, args.verbose, args.coverage)
        sys.exit(result.returncode)
    
    # Run tests based on type
    if args.test_type == "unit":
        result = run_unit_tests(args.verbose, args.coverage)
    elif args.test_type == "integration":
        result = run_integration_tests(args.verbose, args.coverage)
    elif args.test_type == "performance":
        result = run_performance_tests(args.verbose)
    elif args.test_type == "gpu":
        result = run_gpu_tests(args.verbose)
    elif args.test_type == "cpu":
        result = run_cpu_tests(args.verbose)
    else:  # all
        result = run_all_tests(args.verbose, args.coverage)
    
    sys.exit(result.returncode)


if __name__ == "__main__":
    main() 