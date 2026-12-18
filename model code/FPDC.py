class FPDC(nn.Module):
    def __init__(self, c1, c2, dilations=(1, 3, 5)):
        super().__init__()

        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1)

        self.convs = nn.ModuleList(
            nn.Conv2d(c_, c_, 3, padding=d, dilation=d, bias=False)
            for d in dilations
        )

        self.cv2 = Conv(c_ * (1 + len(dilations)), c2, 1)

    def forward(self, x):
        y = self.cv1(x)
        outs = [y]

        for conv in self.convs:
            outs.append(conv(y))

        return self.cv2(torch.cat(outs, dim=1))