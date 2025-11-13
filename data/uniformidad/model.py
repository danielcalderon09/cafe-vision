import timm, torch, torch.nn as nn

class EffNetUniformidad(nn.Module):
    def __init__(self, num_classes=3, math_feat_dim=2, drop=0.2):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0, global_pool='avg')
        d = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d + math_feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(256, num_classes)
        )

    def forward(self, x_img, x_math):
        z = self.backbone(x_img)
        z = torch.cat([z, x_math], dim=1)
        return self.head(z)
