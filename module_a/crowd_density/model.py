
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Convolution + Batch Normalization + ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DilatedBlock(nn.Module):
    """Dilated convolution for wider spatial context."""

    def __init__(self, channels, dilation):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class CrowdDensityNet(nn.Module):

    def __init__(self):
        super().__init__()

        # Frontend: visual feature extraction
        self.frontend = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 32),
            nn.MaxPool2d(2),

            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2),

            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2)
        )

        # Backend: dilated convolutions
        self.backend = nn.Sequential(
            DilatedBlock(128, dilation=2),
            DilatedBlock(128, dilation=2),
            DilatedBlock(128, dilation=2),
            DilatedBlock(128, dilation=2)
        )

        # Density map prediction
        self.output_layer = nn.Conv2d(
            128,
            1,
            kernel_size=1
        )

        self.activation = nn.Softplus()

        self._initialize_weights()

        # Initialize the density output layer with a small bias.
        nn.init.normal_(
            self.output_layer.weight,
            mean=0.0,
            std=0.001
        )

        nn.init.constant_(
            self.output_layer.bias,
            -4.0
        )
    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):

        features = self.frontend(x)

        features = self.backend(features)

        density_map = self.output_layer(features)

        # Density values cannot be negative
        density_map = self.activation(density_map)

        return density_map


# --------------------------------------------------
# Model architecture test
# --------------------------------------------------

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CrowdDensityNet().to(device)

    # Simulate a batch of four 256x256 RGB patches
    sample_input = torch.randn(
        4, 3, 256, 256
    ).to(device)

    with torch.no_grad():

        predicted_density = model(sample_input)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nCROWD DENSITY MODEL TEST")
    print("=" * 40)

    print("Device:", device)
    print("Input shape:", tuple(sample_input.shape))
    print("Output shape:", tuple(predicted_density.shape))
    print("Total parameters:", f"{total_parameters:,}")
    print("Output minimum:", predicted_density.min().item())
    print("Output maximum:", predicted_density.max().item())

    print("\nSUCCESS: Model forward pass completed.")
