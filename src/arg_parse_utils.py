"""
Command-line argument parsing and formatting utilities.

This module provides helper classes and functions to enhance the
standard `argparse` library behavior. It includes a custom help
formatter that dynamically aligns and wraps argument descriptions based
on terminal width, a display utility to print parsed program
configurations in a clean tabular format and a type wrapper that
allows command-line inputs to safely evaluate to Python's `None` object
when provided with null-like strings.
"""


import argparse
import shutil
from typing import Callable, TypeVar


T = TypeVar('T')


class AlignedHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """
    A custom HelpFormatter that aligns all arguments in a single column.

    This formatter overrides the default argparse help menu behavior by
    increasing the column width for argument flags and automatically
    wrapping the description text based on the user's terminal width. It
    inherits from `ArgumentDefaultsHelpFormatter` to also append default
    values to the help strings.
    """

    def __init__(self, prog: str) -> None:
        """
        Initializes the `AlignedHelpFormatter` class.

        This method detects the current terminal width to dynamically
        set the maximum line width before text wrapping occurs. It also
        pushes the starting position of the help descriptions further to
        the right to prevent jagged, multi-line formatting of long
        argument names.

        Args:
            prog (str): The name of the program.
        """
        
        term_width = shutil.get_terminal_size(fallback=(100, 24)).columns

        super().__init__(
            prog,
            max_help_position=42,
            width=min(term_width, 120) 
        )


def print_args(args: argparse.Namespace, prog: str) -> None:
    """
        Prints the configurations of a program.
    
        Prints to standard output the arguments set for the program
        corresponding to the input `argparse.Namespace`.
    
        Args:
            args (argparse.Namespace): The program arguments and their
                values.
            prog (str): The name of the program.
    
        Returns:
            None: This function only prints to standard output.
    """

    args_dict = vars(args)
    header_col1 = 'Argument'
    header_col2 = 'Value'

    max_arg_name_len = max(
        (len(arg_name) for arg_name in args_dict.keys()),
        default=len(header_col1)
    )
    col1_width = max(max_arg_name_len, len(header_col1))
    col2_width = 35

    title = f'{prog} Configurations'
    table_width = col1_width + col2_width + 5
    line_len = max(table_width, len(title) + 2)

    print('=' * line_len)
    print(title.center(line_len))
    print('=' * line_len)
    print(f' {header_col1:<{col1_width}} | {header_col2}')
    print('-' * line_len)

    for arg_name, arg_val in args_dict.items():
        print(f' {arg_name:<{max_arg_name_len}} | {arg_val}')

    print('=' * line_len)


def nullable(target_type: Callable[[str], T]) -> Callable[[str], T | None]:
    """
    Creates an `argparse` type converter that converts null string
    values to `None`.

    This function wraps a standard type casting callable (such as `int`,
    `float`, `str`, etc.) for use in command-line argument parsing. If
    the CLI argument matches a null-like string ('none', 'null', or
    empty string, case-insensitive), it safely evaluates to Python's
    `None` object. Otherwise, it passes the input string directly to the
    target converter.

    Args:
        target_type (Callable[[str], T]): The callable used to parse
            valid string values into type `T`.

    Returns:
        Callable[[str], T | None]: A converter function compatible with
            the 'type' parameter of `argparse.ArgumentParser.
            add_argument` that returns an instance of `T` or `None`.
    """

    def converter(value: str) -> T | None:
        if value.strip().lower() in ('none', 'null', ''):
            return None
        return target_type(value)

    return converter
