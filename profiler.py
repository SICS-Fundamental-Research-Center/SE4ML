#!/usr/bin/env python3
"""
Performance profiling wrapper for SE4ML project.
Tracks execution time of project functions only, excluding library calls.
"""

import cProfile
import pstats
import time
import sys
import os
import signal
from pathlib import Path
from collections import defaultdict

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parent
SE_ROOT = os.path.join(PROJECT_ROOT, "src")
sys.path.insert(0, SE_ROOT)

class ProjectProfiler:
    def __init__(self, time_limit: int = 600):  # 10 minutes default
        self.time_limit = time_limit
        self.start_time = 0
        self.project_files = self._get_project_files()
        self.function_times = defaultdict(float)
        self.function_calls = defaultdict(int)

    def _get_project_files(self) -> set:
        """Get all Python files in the project (src directory)."""
        project_files = set()
        for root, dirs, files in os.walk(SE_ROOT):
            for file in files:
                if file.endswith('.py'):
                    project_files.add(os.path.join(root, file))
        return project_files

    def _is_project_function(self, filename: str) -> bool:
        """Check if the function is from project code, not external libraries."""
        # Normalize path
        filename = os.path.normpath(filename)

        # Check if it's in src directory
        if 'src' in filename:
            return True

        # Check absolute paths
        for proj_file in self.project_files:
            if filename == proj_file or filename in proj_file:
                return True

        return False

    def signal_handler(self, signum, frame):
        """Handle timeout signal."""
        elapsed = time.time() - self.start_time
        print(f"\n\n=== PROFILING TIMEOUT REACHED ({self.time_limit}s) ===")
        print(f"Total elapsed time: {elapsed:.2f}s")
        self._print_results()
        sys.exit(0)

    def _print_results(self):
        """Print profiling results focusing on project functions."""
        print("\n" + "="*80)
        print("PROJECT FUNCTION PERFORMANCE ANALYSIS")
        print("="*80)

        # Sort by total time spent
        sorted_functions = sorted(
            self.function_times.items(),
            key=lambda x: x[1],
            reverse=True
        )

        print(f"{'Function':<60} {'Time (s)':<10} {'Calls':<8} {'Avg (s)':<10}")
        print("-" * 80)

        total_project_time = sum(self.function_times.values())

        for func_name, total_time in sorted_functions:
            if total_time > 0.001:  # Only show functions taking > 1ms
                calls = self.function_calls[func_name]
                avg_time = total_time / calls if calls > 0 else 0
                percentage = (total_time / total_project_time) * 100 if total_project_time > 0 else 0

                # Truncate function name if too long
                display_name = func_name[:57] + "..." if len(func_name) > 60 else func_name
                print(f"{display_name:<60} {total_time:<10.4f} {calls:<8} {avg_time:<10.4f} ({percentage:.1f}%)")

        print("-" * 80)
        print(f"Total time in project functions: {total_project_time:.4f}s")

    def profile_with_cprofile(self):
        """Use cProfile for detailed analysis."""
        print(f"Starting profiling with {self.time_limit}s time limit...")
        print("Press Ctrl+C to stop early and see results")

        # Set up timeout handler
        signal.signal(signal.SIGALRM, self.signal_handler)
        signal.alarm(self.time_limit)

        self.start_time = time.time()

        # Create and start profiler
        profiler = cProfile.Profile()
        profiler.enable()

        try:
            # Import and run the main function
            from utils import exp_utils
            config_path = os.path.join(SE_ROOT, "config.yaml")
            exp_config_path = os.path.join(SE_ROOT, "exp_config.yaml")

            exp_utils.eval_enrich(
                config_path=config_path,
                exp_config_path=exp_config_path
            )

        except KeyboardInterrupt:
            print("\nProfiling interrupted by user.")
        except Exception as e:
            print(f"\nError during profiling: {e}")
        finally:
            signal.alarm(0)  # Cancel alarm
            profiler.disable()

            elapsed = time.time() - self.start_time
            print(f"\nProfiling completed in {elapsed:.2f}s")

            # Process cProfile results
            self._process_cprofile_results(profiler)

    def _process_cprofile_results(self, profiler):
        """Process cProfile results and filter for project functions only."""
        stats = pstats.Stats(profiler)

        # Process raw stats
        for func_key, func_stat in profiler.stats.items():
            filename, line_num, func_name = func_key
            cc, nc, tt, ct, callers = func_stat

            if self._is_project_function(filename):
                # Create a readable function name
                relative_path = os.path.relpath(filename, PROJECT_ROOT)
                display_name = f"{relative_path}:{line_num}:{func_name}"

                self.function_times[display_name] = tt  # Total time in function
                self.function_calls[display_name] = cc  # Call count

        self._print_results()

        # Also save detailed stats to file
        stats.dump_stats('profile_results.prof')
        print(f"\nDetailed profile saved to: profile_results.prof")
        print("To analyze with snakeviz: pip install snakeviz && snakeviz profile_results.prof")

def main():
    """Main entry point for the profiler."""
    import argparse

    parser = argparse.ArgumentParser(description='Profile SE4ML project performance')
    parser.add_argument('--time-limit', type=int, default=600,
                       help='Time limit in seconds (default: 600 = 10 minutes)')

    args = parser.parse_args()

    profiler = ProjectProfiler(time_limit=args.time_limit)
    profiler.profile_with_cprofile()

if __name__ == "__main__":
    main()