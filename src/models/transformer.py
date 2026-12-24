"""
Transformer-based neural network architecture.

This module provides a Transformer network designed for sequence
modeling tasks. The network implements the original Transformer
architecture proposed in the "Attention Is All You Need" paper [1],
which combines positional encodings with a stack of multi-head attention
blocks, but the original decoder is swapped out with a fully connected
feed-forward network in order to project a classification.

1. A. Vaswani et al., "Attention Is All You Need," in Advances in Neural
   Information Processing Systems, 2017, pp. 5998-6008.
"""


import torch
import torch.nn as nn

from src.models.pe import PositionalEncoding


class TransformerNetwork(nn.Module):
    """
    An encoder-only Transformer network for sequence processing.

    This model applies positional encodings to the input sequence using
    the [`PositionalEncoding`][PositionalEncoding] class and passes it
    through a series of Transformer encoder layers to capture global
    context and dependencies. The encoded sequence is then passed
    through a fully connected feed-forward network to produce the final
    output logits for each time step in the sequence.

    Attributes:
        model_type (str): A string identifier for the model
            architecture.
        pos_encoder (PositionalEncoding): The module responsible for
            injecting sequence order information.
        transformer_encoder (nn.TransformerEncoder): The core stack of
            Transformer encoder layers.
        ffn_decoder (nn.Sequential): The final feed-forward network that
            projects the encoded features to the target number of
            classes.
    """

    def __init__(
        self,
        d_model: int,
        n_classes: int,
        n_heads: int,
        d_ffn: int,
        n_enc_layers: int,
        dropout: float = 0.1,
        pe_max_len: int = 3000
    ) -> None:
        """
        Initializes the `TransformerNetwork` class.

        Constructs the positional encoding layer, the stack of
        Transformer encoder layers and the final linear decoder block.

        Args:
            d_model (int): The number of expected features in the input
                and output of the encoder layers.
            n_classes (int): The number of output classes or projection
                dimensions for the final decoder layer.
            n_heads (int): The number of attention heads in the
                multi-head attention Transformer encoder layer.
            d_ffn (int): The dimension of the feed-forward network model
                inside the Transformer encoder layers.
            n_enc_layers (int): The number of encoder layers in the
                Transformer encoder stack.
            dropout (float, optional): The dropout probability. Defaults
                to `0.1`.
            pe_max_len (int, optional): The maximum sequence length for
                the positional encodings. Defaults to `3000`.
        """

        super().__init__()

        self.model_type = 'Transformer'

        self.pos_encoder = PositionalEncoding(
            d_model,
            dropout,
            max_len=pe_max_len
        )

        encoder_layers = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            d_ffn,
            dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers,
            n_enc_layers,
            norm=nn.LayerNorm(d_model)
        )

        self.ffn_decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the Transformer network.

        Adds positional encodings to the input tensor, processes it
        through the Transformer encoder stack and projects the final
        hidden states to the target output dimensions using the
        feed-forward decoder.

        Args:
            x (torch.Tensor): The input sequence tensor of shape
                `(batch_size, sequence_length, d_model)`.

        Returns:
            torch.Tensor: The output logits of shape
                `(batch_size, sequence_length, n_classes)`.
        """

        x = self.pos_encoder(x)
        x_encoded = self.transformer_encoder(x)
        output = self.ffn_decoder(x_encoded)
        return output
