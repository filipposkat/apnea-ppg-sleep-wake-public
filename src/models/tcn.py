"""
Temporal Convolutional Network (TCN) architecture components.

This module provides PyTorch neural network modules for building a TCN,
according to the architecture of [1], which is a modified version of the
TCN architecture proposed in [2]. The TCN is designed for sequential or
time-series data processing and it includes a customized 1D Residual
Block (`ResBlock`) that utilizes dilated convolutions, and the main
'TemporalConvolutionalNetwork' class that stacks these blocks based on
provided configurations.

1. Ramiro Casal, Leandro E. Di Persia, Gastón Schlotthauer, Temporal
   convolutional networks and transformers for classifying the sleep
   stage in awake or asleep using pulse oximetry signals, Journal of
   Computational Science, Volume 59, 2022, 101544, ISSN 1877-7503,
   https://doi.org/10.1016/j.jocs.2021.101544.
2. C. Lea, M. D. Flynn, R. Vidal, A. Reiter and G. D. Hager, "Temporal
   Convolutional Networks for Action Segmentation and Detection," 2017
   IEEE Conference on Computer Vision and Pattern Recognition (CVPR),
   Honolulu, HI, USA, 2017, pp. 1003-1012, doi: 10.1109/CVPR.2017.113.
"""


import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """
    A 1D convolutional residual block with dilation and batch
    normalization.

    This residual block consists of two 1D dilated convolutional layers,
    each followed by batch normalization, ReLU activation and dropout.
    It includes a skip connection that adds the original input to the
    output of the convolutional operations block. If the input
    dimensions (feature channels or sequence length) differ from those
    of the output, a 1D convolutional downsampling layer is
    automatically applied to the skip connection to match dimensions.

    Attributes:
        conv1 (nn.Conv1d): The first 1D dilated convolutional layer.
        conv2 (nn.Conv1d): The second 1D dilated convolutional layer.
        block (nn.Sequential): The sequential container holding the
            convolutional operations.
        downsample (nn.Conv1d | None): The 1D convolutional layer used
            to adjust the shape of the residual connection, if
            necessary.
        relu (nn.ReLU): The final ReLU activation function applied after
            adding the residual.
    """

    def __init__(
        self,
        n_inputs: int,
        n_filters: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dilation_rate: int,
        dropout: float = 0.1
    ) -> None:
        """
        Initializes the `ResBlock` class.

        Sets up the convolutional layers, batch normalization, dropout,
        and configures the conditional downsampling layer for the skip
        connection based on input/output size mismatches.

        Args:
            n_inputs (int): The number of input channels/features.
            n_filters (int): The number of output channels/filters for
                the convolutional layers.
            kernel_size (int): The size of the convolving kernel.
            stride (int): The stride of the convolutions.
            padding (int): The zero-padding added to both sides of the
                input.
            dilation_rate (int): The spacing between kernel elements.
            dropout (float, optional): The dropout probability. Defaults
                to `0.1`.
        """

        super().__init__()

        self.conv1 = nn.Conv1d(
            n_inputs,
            n_filters,
            kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation_rate
        )
        self.conv2 = nn.Conv1d(
            n_filters,
            n_filters,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation_rate
        )

        self.block = nn.Sequential(
            self.conv1,
            nn.BatchNorm1d(n_filters),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            self.conv2,
            nn.BatchNorm1d(n_filters),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout)
        )

        self.downsample: nn.Conv1d | None
        if (n_inputs!=n_filters or stride>1):
            self.downsample = nn.Conv1d(
                n_inputs,
                n_filters,
                kernel_size,
                stride=stride,
                padding=(kernel_size-1) // 2
            )
        else:
            self.downsample = None

        self.relu = nn.ReLU(inplace=True)

        # self._init_weights()

    # def _init_weights(self) -> None:
    #     self.conv1.weight.data.normal_(0, 0.01)
    #     self.conv2.weight.data.normal_(0, 0.01)
    #     if self.downsample is not None:
    #         self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the residual block.

        Processes the input tensor through the sequential convolutional
        block and adds it to the (downsampled) residual connection
        before applying a final ReLU activation.

        Args:
            x (torch.Tensor): The input tensor of shape
                `(batch_size, n_inputs, sequence_length)`.

        Returns:
            torch.Tensor: The output tensor of shape
                `(batch_size, n_filters, output_sequence_length)`.
        """

        out = self.block(x)
        res = self.downsample(x) if self.downsample is not None else x
        
        return self.relu(out + res)


class TemporalConvolutionalNetwork(nn.Module):
    """
    A Temporal Convolutional Network (TCN) built with stacked residual
    blocks.

    This module constructs a sequence of 1D residual blocks
    ([`ResBlock`][tcn.ResBlock]) to form a TCN. It allows for
    layer-by-layer configuration of filter counts, kernel sizes, strides
    and dilation rates to effectively capture temporal dependencies
    across different receptive fields in sequential data.

    Attributes:
        model_type (str): A string identifier for the model
            architecture.
        tcn (nn.Sequential): The sequential container holding the
            stacked `ResBlock` layers.
    """

    def __init__(
        self,
        n_inputs: int,
        n_filters: list[int],
        kernel_sizes: list[int],
        strides: list[int],
        dilation_rates: list[int],
        dropout: float = 0.1
    ) -> None:
        """
        Initializes the `TemporalConvolutionalNetwork` class.

        Builds the TCN by iterating over the provided lists of layer
        configurations. It calculates the appropriate padding for each
        layer to maintain temporal alignment and stacks them into a
        PyTorch Sequential module.

        Args:
            n_inputs (int): The number of input channels/features of the
                network.
            n_filters (list[int]): A list of the number of output
                filters for each respective layer.
            kernel_sizes (list[int]): A list of kernel sizes for each
                layer.
            strides (list[int]): A list of strides for each layer.
            dilation_rates (list[int]): A list of dilation rates for
                each layer.
            dropout (float, optional): The dropout probability applied
                across all blocks. Defaults to `0.1`.
        """

        super().__init__()

        self.model_type = 'Temporal Convolutional Network'

        layers = []
        n_layers = len(n_filters)

        for i in range(n_layers):
            layer_n_inputs = n_filters[i - 1] if i != 0 else n_inputs
            kernel_size = kernel_sizes[i]
            dilation_rate = dilation_rates[i]

            padding = (kernel_size-1)*dilation_rate // 2

            layers.append(
                ResBlock(
                    layer_n_inputs,
                    n_filters[i],
                    kernel_size,
                    strides[i],
                    padding,
                    dilation_rate,
                    dropout
                )
            )

        self.tcn = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the Temporal Convolutional Network.

        Passes the input sequential tensor through all the stacked
        residual blocks.

        Args:
            x (torch.Tensor): The input tensor of shape
                `(batch_size, n_inputs, sequence_length)`.

        Returns:
            torch.Tensor: The output tensor of the final residual block,
                with shape
                `(batch_size, final_n_filters, output_sequence_length)`.
        """

        return self.tcn(x)
