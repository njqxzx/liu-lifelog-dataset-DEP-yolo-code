class LearnableSobelConv(nn.Module):
    def __init__(self, channel, mode="sobel_learnable"):
        super().__init__()

        self.conv_x = nn.Conv2d(
            channel, channel, 3, 1, 1,
            groups=channel, bias=False
        )
        self.conv_y = nn.Conv2d(
            channel, channel, 3, 1, 1,
            groups=channel, bias=False
        )

        if mode in ("sobel_learnable", "sobel_fixed"):
            sobel = np.array([
                [1, 2, 1],
                [0, 0, 0],
                [-1, -2, -1]
            ], dtype=np.float32)

            sobel_x = torch.tensor(
                sobel.T, dtype=torch.float32
            ).unsqueeze(0).unsqueeze(0)

            sobel_y = torch.tensor(
                sobel, dtype=torch.float32
            ).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                self.conv_x.weight.copy_(
                    sobel_x.repeat(channel, 1, 1, 1)
                )
                self.conv_y.weight.copy_(
                    sobel_y.repeat(channel, 1, 1, 1)
                )

            if mode == "sobel_fixed":
                self.conv_x.weight.requires_grad_(False)
                self.conv_y.weight.requires_grad_(False)

        elif mode == "random_learnable":
            # 使用 nn.Conv2d 默认的随机初始化
            pass

        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, x):
        return self.conv_x(x) + self.conv_y(x)

class EIEStemBase(nn.Module):
    def __init__(self, inc, hidc, ouc, edge_mode):
        super().__init__()

        self.conv1 = Conv(inc, hidc, 3, 2)

        self.edge = LearnableSobelConv(
            hidc, mode=edge_mode
        )

        self.gate = nn.Sequential(
            nn.Conv2d(hidc, hidc, 1),
            nn.Sigmoid()
        )

        self.pool = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.MaxPool2d(2, 1, 0, ceil_mode=True)
        )

        self.conv2 = Conv(hidc * 2, hidc, 3, 2)
        self.conv3 = Conv(hidc, ouc, 1)

    def forward(self, x):
        x = self.conv1(x)

        edge = self.edge(x)
        edge = edge * self.gate(x)

        x = torch.cat([edge, self.pool(x)], dim=1)
        x = self.conv2(x)
        x = self.conv3(x)

        return x



class DPEStem(EIEStemBase):
    def __init__(self, inc, hidc, ouc):
        super().__init__(inc, hidc, ouc, "sobel_learnable")



class Sobel-Fixed(EIEStemBase):
    def __init__(self, inc, hidc, ouc):
        super().__init__(inc, hidc, ouc, "sobel_fixed")



class Random(EIEStemBase):
    def __init__(self, inc, hidc, ouc):
        super().__init__(inc, hidc, ouc, "random_learnable")