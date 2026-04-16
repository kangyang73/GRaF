import torch
import torch.nn as nn
import torch.nn.functional as F


def make_conv_3by3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
        padding_mode="reflect",
    )


def make_conv_1by1(in_planes, out_planes, stride=1):
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=1, stride=stride, bias=False, padding_mode="reflect"
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes,
        planes,
        stride=1,
        downsample=None,
        groups=1,
        base_width=64,
        dilation=1,
        norm_layer=None,
    ):
        super(BasicBlock, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")

        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")

        self.conv1 = make_conv_3by3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes, track_running_stats=False, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = make_conv_3by3(planes, planes)
        self.bn2 = norm_layer(planes, track_running_stats=False, affine=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, feat):
        identity = feat

        out = self.conv1(feat)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(feat)

        out += identity
        out = self.relu(out)

        return out


class ConvBnElu(nn.Module):
    def __init__(self, num_in_layers, num_out_layers, kernel_size, stride):
        super(ConvBnElu, self).__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            num_in_layers,
            num_out_layers,
            kernel_size=kernel_size,
            stride=stride,
            padding=(self.kernel_size - 1) // 2,
            padding_mode="reflect",
        )
        self.bn = nn.InstanceNorm2d(num_out_layers, track_running_stats=False, affine=True)

    def forward(self, feat):
        return F.elu(self.bn(self.conv(feat)), inplace=True)


class UpConv(nn.Module):
    def __init__(self, num_in_layers, num_out_layers, kernel_size, scale):
        super(UpConv, self).__init__()
        self.scale = scale
        self.conv = ConvBnElu(num_in_layers, num_out_layers, kernel_size, 1)

    def forward(self, feat):
        feat = nn.functional.interpolate(
            feat, scale_factor=self.scale, align_corners=True, mode="bilinear",
        )
        return self.conv(feat)


class ResUNet(nn.Module):
    def __init__(
        self,
        encoder="resnet34",
        in_ch=1,
        coarse_out_ch=32,
        fine_out_ch=32,
        norm_layer=None,
        single_net=True,
    ):
        super(ResUNet, self).__init__()

        assert encoder in [
            "resnet18",
            "resnet34",
            "resnet50",
            "resnet101",
            "resnet152",
        ], "Incorrect encoder type"

        if encoder in ["resnet18", "resnet34"]:
            filters = [64, 128, 256, 512]
        else:
            filters = [256, 512, 1024, 2048]

        self.single_net = single_net

        if self.single_net:
            self.coarse_out_ch = coarse_out_ch
            self.fine_out_ch = coarse_out_ch
            out_ch = coarse_out_ch
        else:
            self.coarse_out_ch = coarse_out_ch
            self.fine_out_ch = fine_out_ch
            out_ch = coarse_out_ch + fine_out_ch

        if encoder == "resnet18":
            layers = [2, 2, 2, 2]
        elif encoder in ["resnet34", "resnet50"]:
            layers = [3, 4, 6, 3]
        elif encoder == "resnet101":
            layers = [3, 4, 23, 3]
        else:  # resnet152
            layers = [3, 8, 36, 3]
        if norm_layer is None:
            norm_layer = nn.InstanceNorm2d

        self._norm_layer = norm_layer
        self.dilation = 1
        block = BasicBlock
        replace_stride_with_dilation = [False, False, False]
        self.inplanes = 64
        self.groups = 1
        self.base_width = 64

        self.conv1 = nn.Conv2d(
            in_ch,
            self.inplanes,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
            padding_mode="reflect",
        )

        self.bn1 = norm_layer(self.inplanes, track_running_stats=False, affine=True)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 64, layers[0], stride=2)
        self.layer2 = self._make_layer(
            block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0],
        )
        self.layer3 = self._make_layer(
            block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1],
        )

        self.upconv3 = UpConv(filters[2], 128, 3, 2)
        self.iconv3 = ConvBnElu(filters[1] + 128, 128, 3, 1)
        self.upconv2 = UpConv(128, 64, 3, 2)
        self.iconv2 = ConvBnElu(filters[0] + 64, out_ch, 3, 1)

        self.out_conv = nn.Conv2d(out_ch, out_ch, 1, 1)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation

        if dilate:
            self.dilation *= stride
            stride = 1

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                make_conv_1by1(self.inplanes, planes * block.expansion, stride),
                norm_layer(
                    planes * block.expansion, track_running_stats=False, affine=True,
                ),
            )

        layers = []
        layers.append(
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation,
                norm_layer,
            )
        )

        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def skipconnect(self, feat_small, feat_large):
        diff_h = feat_large.size()[2] - feat_small.size()[2]
        diff_w = feat_large.size()[3] - feat_small.size()[3]

        feat_small = F.pad(
            feat_small,
            (diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2),
        )

        return torch.cat([feat_large, feat_small], dim=1)

    def forward(self, feat):
        feat = self.relu(self.bn1(self.conv1(feat)))

        feat_enc1 = self.layer1(feat)
        feat_enc2 = self.layer2(feat_enc1)
        feat_enc3 = self.layer3(feat_enc2)

        feat_dec = self.upconv3(feat_enc3)
        feat_dec = self.skipconnect(feat_enc2, feat_dec)
        feat_dec = self.iconv3(feat_dec)

        feat_dec = self.upconv2(feat_dec)
        feat_dec = self.skipconnect(feat_enc1, feat_dec)
        feat_dec = self.iconv2(feat_dec)

        feat_out = self.out_conv(feat_dec)

        if self.single_net:
            feat_coarse = feat_out
            feat_fine = feat_out
        else:
            feat_coarse = feat_out[:, :self.coarse_out_ch, :]
            feat_fine = feat_out[:, -self.fine_out_ch:, :]

        return feat_coarse, feat_fine
