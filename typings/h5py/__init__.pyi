"""Type stubs for the h5py module."""

from typing import Any, Iterator

import numpy as np


class AttributeManager:
    def __getitem__(self, key) -> Any: ...
    def __setitem__(self, key, value) -> None: ...
    

class Dataset:
    shape: tuple[int, ...]
    dtype: Any
    attrs: AttributeManager
    
    def __getitem__(self, key: Any) -> np.ndarray: ...
    def __setitem__(self, key: Any, value: Any) -> None: ...
    def __len__(self) -> int: ...


class Group:
    attrs: AttributeManager

    def keys(self) -> list[str]: ...
    def __iter__(self) -> Iterator[str]: ...
    def __len__(self) -> int: ...

    def create_dataset(
        self, 
        name: str,
        shape: tuple[int, ...] = ...,
        dtype: Any = ...,
        data: np.ndarray = ...,
        compression: str | None = ...,
        compression_opts: int | None = ...,
        chunks: bool | tuple[int, ...] | None = ...
    ) -> Dataset: ...

    def create_group(self, name: str) -> 'Group': ...
    def require_group(self, name: str) -> 'Group': ...

    def __getitem__(self, key: str) -> 'Group'|Dataset: ...


class File(Group):
    def __init__(
        self,
        name: str,
        mode: str = ...,
        rdcc_nbytes: int | None = ...,
    ) -> None: ...
    def __enter__(self) -> 'File': ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
    