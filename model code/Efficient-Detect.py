class Efficient_Detect(nn.Module):
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)

        self.reg_max = 20
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        # ---------------------------
        # 1. Regression branch (light)
        # ---------------------------
        self.reg_stem = nn.ModuleList(
            nn.Sequential(
                Conv(x, x, 3, g=max(x // 16, 1)),
                Conv(x, x, 3, g=max(x // 16, 1))
            ) for x in ch
        )

        # IoU-aware regression refinement
        self.reg_refine = nn.ModuleList(
            nn.Conv2d(x, x, 1) for x in ch
        )

        self.cv2 = nn.ModuleList(
            nn.Conv2d(x, 4 * self.reg_max, 1) for x in ch
        )

        # ---------------------------
        # 2. Classification branch (stronger)
        # ---------------------------
        self.cls_stem = nn.ModuleList(
            nn.Sequential(
                Conv(x, x, 3),
                Conv(x, x, 1)
            ) for x in ch
        )

        # 🔥 ECA attention (very light)
        self.cls_attn = nn.ModuleList(
            ECA(x) for x in ch
        )

        self.cv3 = nn.ModuleList(
            nn.Conv2d(x, nc, 1) for x in ch
        )

        # ---------------------------
        # 3. Logit calibration (key!)
        # ---------------------------
        self.cls_scale = nn.Parameter(torch.ones(1))
        self.cls_bias = nn.Parameter(torch.zeros(1))

        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        shape = x[0].shape  # BCHW

        for i in range(self.nl):
            # -------- Regression --------
            reg_feat = self.reg_stem[i](x[i])
            reg_feat = self.reg_refine[i](reg_feat)
            box = self.cv2[i](reg_feat)

            # -------- Classification --------
            cls_feat = self.cls_stem[i](x[i])
            cls_feat = self.cls_attn[i](cls_feat)
            cls = self.cv3[i](cls_feat)

            # 🔥 confidence calibration
            cls = cls * self.cls_scale + self.cls_bias

            x[i] = torch.cat((box, cls), 1)

        if self.training:
            return x

        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                xi.transpose(0, 1)
                for xi in make_anchors(x, self.stride, 0.5)
            )
            self.shape = shape

        x_cat = torch.cat(
            [xi.view(shape[0], self.no, -1) for xi in x], 2
        )

        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = dist2bbox(
            self.dfl(box),
            self.anchors.unsqueeze(0),
            xywh=True,
            dim=1
        ) * self.strides

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a.bias.data[:] = 1.0
            b.bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)