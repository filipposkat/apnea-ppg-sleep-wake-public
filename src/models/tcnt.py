"""
Hybrid TCN-Transformer (TCnT) neural network architecture.

This module provides a unified model proposed in [1] that combines the
local feature extraction and downsampling capabilities of a Temporal
Convolutional Network (TCN) with the long-range global context modeling
of a Transformer network.

1. Ramiro Casal, Leandro E. Di Persia, Gastón Schlotthauer, Temporal
   convolutional networks and transformers for classifying the sleep
   stage in awake or asleep using pulse oximetry signals, Journal of
   Computational Science, Volume 59, 2022, 101544, ISSN 1877-7503,
   https://doi.org/10.1016/j.jocs.2021.101544.
"""


import torch
import torch.nn as nn

from src.models.tcn import TemporalConvolutionalNetwork
from src.models.transformer import TransformerNetwork


class TCnTNetwork(nn.Module):
    """
    A hybrid neural network combining a TCN and a Transformer.

    This model processes sequential input through a Temporal
    Convolutional Network
    ([`TemporalConvolutionalNetwork`][TemporalConvolutionalNetwork]
    class) to extract localized temporal features and reduce the
    sequence length. The resulting embeddings are then transposed and
    passed into a Transformer network
    ([`TransformerNetwork`][TransformerNetwork] class), which models
    complex, long-range dependencies across the sequence and projects
    the output to the target number of classes.

    Attributes:
        model_type (str): A string identifier for the model
            architecture.
        tcn (TemporalConvolutionalNetwork): The TCN module used for
            initial embedding extraction and temporal downsampling.
        transformer (TransformerNetwork): The Transformer module used
            for sequence modeling and classification.
    """

    def __init__(
        self,
        n_inputs: int,
        n_classes: int,
        tcn_kwargs: dict,
        transformer_kwargs: dict
    ) -> None:
        """
        Initializes the TCnTNetwork class.

        Constructs the hybrid architecture by instantiating the TCN and
        Transformer sub-networks using the provided configurations.

        Args:
            n_inputs (int): The number of channels/features of the
                initial input sequence.
            n_classes (int): The number of output classes for the final
                Transformer projection layer.
            tcn_kwargs (dict): A dictionary of keyword arguments to
                configure the network of the
                `TemporalConvolutionalNetwork` class (e.g. filter sizes,
                strides, dilations, etc.).
            transformer_kwargs (dict): A dictionary of keyword arguments
                to configure the network of the `TransformerNetwork`
                class (e.g. number of attention heads, number of encoder
                layers, etc.).
        """

        super().__init__()

        self.model_type = 'TCN + Transformer'

        self.tcn = TemporalConvolutionalNetwork(
            n_inputs,
            **tcn_kwargs
        )
        self.transformer = TransformerNetwork(
            n_classes=n_classes,
            **transformer_kwargs
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the TCnT network.

        Passes the input tensor through the TCN feature extractor,
        transposes the spatial and channel dimensions before inputting
        the resulting tensor through theTransformer and computes the
        final logits.

        Args:
            inputs (torch.Tensor): The input sequence tensor of shape
                `(batch_size, channels, sequence_length)`.

        Returns:
            torch.Tensor: The output logits of shape
                `(batch_size, downsampled_sequence_length, n_classes)`.
        """
        
        # Input size:  [batch_size (N), channels (C), seq_len (L)]
        tcn_output = self.tcn(inputs)
        # Output size: [N, d_model, L/30]
        tcn_output = tcn_output.transpose(1, 2).contiguous()
        # Output size: [N, L/30, d_model]
        transformer_output = self.transformer(tcn_output)
        # Output size: [N, L/30, 5]

        return transformer_output
    