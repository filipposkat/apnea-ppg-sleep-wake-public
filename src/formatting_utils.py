"""
Helper functions for data formatting.

This module provides helper functions to handle common string formatting
tasks, such as converting time durations into readable timestamps and
padding individual MESA subject IDs, as well as multiple saved in JSON
files. These tools help maintain consistent data representations and
reduce code redundancy across the pipelines of the project.
"""


import json


def full_time_string(duration_sec: int | float) -> str:
    """
    Converts a duration in seconds into a formatted timestamp string.

    This function takes a time duration in seconds (including fractional
    seconds) and converts it into the standard digital clock format of
    Hours:Minutes:Seconds.Milliseconds (H:MM:SS.mmm).

    Args:
        duration_sec (int | float): The total duration in seconds.

    Returns:
        str: The formatted time string (e.g., `"1:05:09.125"`).
    """

    hours = int(duration_sec // 3600)
    minutes = int((duration_sec % 3600) // 60)
    seconds = int((duration_sec % 3600) % 60)
    milliseconds = round((duration_sec - int(duration_sec)) * 1000)

    return f'{hours}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}'


def mesa_id_str(subject_id: int) -> str:
    """
    Converts a subject id value to a `str` adhering to MESA file name
    format.

    This function takes an int value corresponding to a MESA subject id
    and turns it into a `str` that adheres to the MESA file name format.
    It accomplishes it by padding the number with zeroes until it is 4
    digits long and then converting it into a string. For example, an
    `int` value of `1` is converted into the string `'0001'`.

    Args:
        subject_id (int): The subject id value to be converted.

    Returns:
        str: The given id formatted as a `str`.
    """

    return f'{subject_id:04}'


def json_ids_to_strings(
    input_json_path: str,
    output_json_path: str | None = None
) -> dict:
    """
    Converts numerical subject IDs in a JSON file to strings of MESA
    subject ID format.

    This function reads a JSON file structured as a dictionary of lists 
    containing integer IDs. It iterates through the dictionary and
    converts every integer ID into the MESA subject ID string, which is
    a 4-character string padded with leading zeros (e.g., the integer
    `1` becomes the string `'0001'`). The converted dictionary can
    optionally be saved to a new JSON file on disk.

    Args:
        input_json_path (str): The file path to the JSON file containing 
            the original integer subject IDs.
        output_json_path (str | None, optional): The file path where
            the converted JSON file should be saved. Defaults to `None`.

    Returns:
        dict: The original dictionary of the input json file but with
            IDs converted to the MESA subject ID format.
    """
    
    with open(input_json_path, 'r') as file:
        data_dict = json.load(file)

    converted_data_dict = {
        key: [f"{subject_id:04}" for subject_id in id_list]
        for key, id_list in data_dict.items()
    }

    if output_json_path:
        with open(output_json_path, 'w') as file:
            json.dump(converted_data_dict, file, indent=4)
        print(f'Converted dictionary saved to: {output_json_path}.\n')

    return converted_data_dict
