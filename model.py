import torch
import torch.nn as nn
import timm

NUM_CLASSES_TASK1 = 14
NUM_CLASSES_TASK2 = 4
NUM_CLASSES_TASK3 = 3

class MTL_EndoscopyNet(nn.Module):
    def __init__(self, 
                 backbone_name='efficientnet_b2', 
                 pretrained=True,
                 num_task1=NUM_CLASSES_TASK1,
                 num_task2=NUM_CLASSES_TASK2,
                 num_task3=NUM_CLASSES_TASK3):
 
        super(MTL_EndoscopyNet, self).__init__()
        
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained)
        
        try:
            # For models like EfficientNet, ResNet...
            num_features = self.backbone.get_classifier().in_features
            # "Remove" Original classifier of backbone
            self.backbone.reset_classifier(0)
        except AttributeError:
            # For models like ViT (Vision Transformer)
            num_features = self.backbone.head.in_features
            self.backbone.head = nn.Identity()

        print(f"Backbone: {backbone_name}")
        print(f"Số lượng features đầu ra (Backbone): {num_features}")

        self.head_task1 = nn.Sequential(
            nn.Dropout(0.2), 
            nn.Linear(num_features, num_task1)
        )

        self.head_task2 = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(num_features, num_task2)
        )
        
        self.head_task3 = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(num_features, num_task3)
        )

    def forward(self, x):
        features = self.backbone(x)
        out1 = self.head_task1(features)
        out2 = self.head_task2(features) 
        out3 = self.head_task3(features) 
        return out1, out2, out3

if __name__ == '__main__':
    dummy_image = torch.randn(2, 3, 224, 224) 
    print("Đang khởi tạo mô hình MTL_EndoscopyNet...")
    model = MTL_EndoscopyNet(backbone_name='efficientnet_b4', pretrained=False)
    print("\nRunning forward pass (test)...")
    try:
        output1, output2, output3 = model(dummy_image)
        print("\nKiểm tra thành công!")
        print(f"  - Output Task 1 (14 class) shape: {output1.shape}")
        print(f"  - Output Task 2 (4 class) shape:  {output2.shape}") 
        print(f"  - Output Task 3 (3 class) shape:  {output3.shape}") 
    except Exception as e:
        print(f"\nError while forward pass: {e}")
        print("Hãy kiểm tra lại kích thước ảnh (image size) and backbone name.")
