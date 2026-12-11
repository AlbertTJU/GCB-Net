import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import VGG16_BN_Weights


class FFM(nn.Module):
    """Feature fusion module (FFM) with a built-in feature enhancement branch (FEM).

    The encoder feature is refined by a FEM-style branch (two stacked 3x3
    conv-bn blocks) and fused with the up-sampled decoder feature produced
    by a bottleneck branch (1x1 -> 3x3 -> 1x1). Both branches are combined
    with an element-wise sum, followed by an optional channel-reducing
    3x3 conv-bn-relu block.

    Note: conv biases are initialized to 2 to keep activations in the
    responsive regime of ReLU at the beginning of training.
    """

    def __init__(self, channels, need_downchannels=True):
        super(FFM, self).__init__()

        # FEM branch applied to the encoder feature (3x3 -> BN -> ReLU -> 3x3 -> BN)
        self.conv_groups_h = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(channels),
        )

        # Bottleneck branch applied to the decoder feature (1x1 -> 3x3 -> 1x1)
        self.conv_groups_v = nn.Sequential(
            nn.Conv2d(channels, int(channels / 2), kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(int(channels / 2)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(channels / 2), int(channels / 2), kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(int(channels / 2)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(channels / 2), channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(channels),
        )

        # Channel-reducing operation after the element-wise sum
        self.down_channels = nn.Sequential(
            nn.Conv2d(channels, int(channels / 2), kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(int(channels / 2)),
            nn.ReLU(inplace=True),
        )

        self.need_downchannels = need_downchannels

        for modules in [self.conv_groups_v, self.conv_groups_h, self.down_channels]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    m.bias.data.fill_(2)

    def forward(self, conv_h, conv_v):
        conv_h = self.conv_groups_h(conv_h)
        conv_v = self.conv_groups_v(conv_v)

        x = F.relu(conv_h + conv_v)

        if self.need_downchannels:
            x = self.down_channels(x)

        return x


class GCBNet(nn.Module):
    """GCB-Net: a simple yet effective fully convolutional U-shape
    encoder-decoder network for edge detection.

    The encoder is a VGG-16 (with BN) backbone pre-trained on ImageNet.
    The decoder enhances and fuses multi-scale encoder features with
    FFM blocks and generates crisp edge maps without postprocessing.
    """

    def __init__(self):
        super(GCBNet, self).__init__()

        pretrained_model = models.vgg16_bn(weights=VGG16_BN_Weights.DEFAULT)

        # Encoder: the five stages of VGG-16
        self.feature1 = nn.Sequential(*list(pretrained_model.features.children())[:6])
        self.feature2 = nn.Sequential(*list(pretrained_model.features.children())[6:13])
        self.feature3 = nn.Sequential(*list(pretrained_model.features.children())[13:23])
        self.feature4 = nn.Sequential(*list(pretrained_model.features.children())[23:33])
        self.feature5 = nn.Sequential(*list(pretrained_model.features.children())[33:43])
        self.conv1x1 = nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0, bias=False)

        # Group-wise transposed convolutions for up-sampling
        self.up_5 = nn.ConvTranspose2d(512, 512, 4, stride=2, padding=1, groups=512)
        self.up_4 = nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, groups=256)
        self.up_3 = nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1, groups=128)
        self.up_2 = nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1, groups=64)

        # Decoder: feature enhancement and fusion at each stage
        self.fuse_5 = FFM(512, False)
        self.fuse_4 = FFM(512, True)
        self.fuse_3 = FFM(256, True)
        self.fuse_2 = FFM(128, True)
        self.fuse_1 = FFM(64, False)

        self.gen_final_feat = nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        # 1. Bottom-up path (encoder)
        conv1 = self.feature1(x)  # 1/1   C=64
        conv2 = self.feature2(conv1)  # 1/2  C=128
        conv3 = self.feature3(conv2)  # 1/4  C=256
        conv4 = self.feature4(conv3)  # 1/8  C=512
        conv5 = self.feature5(conv4)  # 1/16 C=512
        conv6 = self.conv1x1(conv5)  # 1/16 C=512

        # 2. Top-down path (decoder)
        x6 = conv6
        x6_fuse = self.fuse_5(conv5, x6)  # 1/16 C=512

        x5 = self.up_5(x6_fuse)
        x5_fuse = self.fuse_4(conv4, x5)  # 1/8 C=256

        x4 = self.up_4(x5_fuse)
        x4_fuse = self.fuse_3(conv3, x4)  # 1/4 C=128

        x3 = self.up_3(x4_fuse)
        x3_fuse = self.fuse_2(conv2, x3)  # 1/2 C=64

        x2 = self.up_2(x3_fuse)
        x2_fuse = self.fuse_1(conv1, x2)  # 1 C=64

        final_feat = self.gen_final_feat(x2_fuse)
        final_feat = torch.sigmoid(final_feat)

        return final_feat


if __name__ == "__main__":
    model = GCBNet()
    x = torch.randn(1, 3, 480, 320)
    y = model(x)
    print(y.shape)

    total = sum(param.nelement() for param in model.parameters())
    print("Number of parameters: %.2fM" % (total / 1e6))
