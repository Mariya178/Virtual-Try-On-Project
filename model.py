import torch
import torch.nn as nn

class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super(ResnetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
            nn.InstanceNorm2d(dim)
        )

    def forward(self, x):
        return x + self.conv_block(x)  # Skip connection

class ContentEncoder(nn.Module):
    def __init__(self, input_channels=3, ngf=64, n_downsampling=2):
        super(ContentEncoder, self).__init__()

        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, ngf, kernel_size=7, padding=0, bias=True),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True)
        ]

        # Downsampling
        for i in range(n_downsampling):
            mult = 2**i
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=True),
                nn.InstanceNorm2d(ngf * mult * 2),
                nn.ReLU(True)
            ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

class Generator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=6):
        super(Generator, self).__init__()

        # Content encoder
        self.content_encoder = ContentEncoder(input_channels=input_nc, ngf=ngf)

        # Pose encoder
        self.pose_encoder = ContentEncoder(input_channels=18, ngf=ngf)

        # Clothing encoder
        self.clothing_encoder = ContentEncoder(input_channels=3, ngf=ngf)

        # Fusion module (concatenate and process with conv layers)
        mult = 2**2  # After 2 downsampling layers
        fusion_nc = ngf * mult * 3  # 3 encoders

        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_nc, ngf * mult, kernel_size=3, padding=1, bias=True),
            nn.InstanceNorm2d(ngf * mult),
            nn.ReLU(True)
        )

        # Resnet blocks
        resnet_blocks = []
        for i in range(n_blocks):
            resnet_blocks += [ResnetBlock(ngf * mult)]
        self.resnet_blocks = nn.Sequential(*resnet_blocks)

        # Upsampling
        upsampling = []
        for i in range(2):
            mult = 2**(2 - i)
            upsampling += [
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),
                nn.InstanceNorm2d(int(ngf * mult / 2)),
                nn.ReLU(True)
            ]
        self.upsampling = nn.Sequential(*upsampling)

        # Final output layer
        self.final = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        )

    def forward(self, person, pose_map, warped_clothing):
        # Encode inputs
        person_features = self.content_encoder(person)
        pose_features = self.pose_encoder(pose_map)
        clothing_features = self.clothing_encoder(warped_clothing)

        # Concatenate features
        concat_features = torch.cat((person_features, pose_features, clothing_features), 1)

        # Fusion
        fused_features = self.fusion(concat_features)

        # ResNet blocks
        resnet_out = self.resnet_blocks(fused_features)

        # Upsampling
        upsampled = self.upsampling(resnet_out)

        # Final output
        output = self.final(upsampled)

        return output

class Discriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super(Discriminator, self).__init__()

        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True)
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1, bias=True),
                nn.InstanceNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1, bias=True),
            nn.InstanceNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        ]

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)
