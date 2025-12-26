"""
ConvLSTM Model for Sea Level Anomaly Prediction
"""
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """Single ConvLSTM cell with convolutional gates."""

    def __init__(self, input_dim, hidden_dim, kernel_size):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size[0] // 2, kernel_size[1] // 2

        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding
        )

    def initialize(self, inputs):
        batch_size, _, height, width = inputs.size()
        device = inputs.device
        self.hidden_state = torch.zeros(batch_size, self.hidden_dim, height, width, device=device)
        self.cell_state = torch.zeros(batch_size, self.hidden_dim, height, width, device=device)

    def forward(self, inputs, first_step=False):
        if first_step:
            self.initialize(inputs)

        combined = torch.cat([inputs, self.hidden_state], dim=1)
        gates = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(gates, self.hidden_dim, dim=1)

        i = torch.sigmoid(cc_i)  # input gate
        f = torch.sigmoid(cc_f)  # forget gate
        o = torch.sigmoid(cc_o)  # output gate
        g = torch.tanh(cc_g)     # cell gate

        self.cell_state = f * self.cell_state + i * g
        self.hidden_state = o * torch.tanh(self.cell_state)

        return self.hidden_state


class ConvLSTM(nn.Module):
    """
    Multi-layer ConvLSTM for spatiotemporal prediction.

    Args:
        input_dim: Number of input channels
        hidden_dim: List of hidden channels for each layer
        output_dim: Number of output channels
        kernel_size: Convolution kernel size (height, width)
    """

    def __init__(self, input_dim, hidden_dim, output_dim, kernel_size):
        super().__init__()
        self.num_layers = len(hidden_dim)

        layers = []
        for i in range(self.num_layers):
            in_dim = input_dim if i == 0 else hidden_dim[i - 1]
            layers.append(ConvLSTMCell(in_dim, hidden_dim[i], kernel_size))

        self.layers = nn.ModuleList(layers)
        self.output_conv = nn.Conv2d(hidden_dim[-1], output_dim, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch, time, channels, height, width)
        Returns:
            Output tensor of shape (batch, 1, channels, height, width)
        """
        batch, time_steps, channels, height, width = x.shape

        for t in range(time_steps):
            frame = x[:, t]
            first_step = (t == 0)
            for layer in self.layers:
                frame = layer(frame, first_step=first_step)

        output = self.output_conv(frame)
        return output[:, None]  # Add time dimension
