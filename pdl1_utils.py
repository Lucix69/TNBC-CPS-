import torch
import cv2
import sys
from pathlib import Path

# Add PD-L1 predictor to path
PDL1_PATH = Path(__file__).parent / "TNBC" / "PD-L1_predictor"
sys.path.insert(0, str(PDL1_PATH))

try:
    from models.he_resnet import HE_Classifier
    import torchvision.transforms as transforms
    PDL1_AVAILABLE = True
except ImportError as e:
    print(f"Warning: PD-L1 predictor not available: {e}")
    PDL1_AVAILABLE = False


class PDL1InferenceEngine:
    def __init__(self, model_path, device=None):
        if not PDL1_AVAILABLE:
            raise RuntimeError("PD-L1 models not available.")
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        if model_path:
            self.load_model(model_path)

    def load_model(self, checkpoint_path):
        self.model = HE_Classifier(input_size=512, input_channels=3, sphereface_size=12)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        try:
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=True)
        except Exception:
            import torchvision.models as models
            import torch.nn as nn
            self.model = models.resnet18(pretrained=False)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, 2)
            self.model.load_state_dict(checkpoint, strict=True)

        self.model = self.model.to(self.device)
        self.model.eval()

    def predict_image(self, image_path):
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        
        im = cv2.imread(str(image_path))
        if im is None:
            raise ValueError(f"Could not load image: {image_path}")

        h, w, c = im.shape
        center_margin = (w - h) // 2
        if center_margin > 0:
            im = im[:, center_margin:-center_margin]
        elif center_margin < 0:
            im = im[-center_margin:center_margin, :]

        im = cv2.resize(im, dsize=(512, 512), interpolation=cv2.INTER_LINEAR)
        
        normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.9357, 0.8253, 0.8998), (0.0787, 0.1751, 0.1125)),
        ])
        
        # Note: ToTensor already divides by 255.0, so passing im directly
        im_tensor = normalize(im).unsqueeze(0).to(self.device).float()

        sm = torch.nn.Softmax(dim=1)
        with torch.no_grad():
            outputs = self.model(im_tensor)
            if outputs.dim() == 4:
                outputs_sm = sm(outputs)
                score = outputs_sm[:, 1].float().mean((1, 2)).cpu().item()
            else:
                outputs_sm = sm(outputs)
                score = outputs_sm[:, 1].item()
        
        return {
            "pdl1_score": score,
            "prediction": "Positive" if score > 0.5 else "Negative"
        }

_pdl1_engine = None
def get_pdl1_engine(model_path):
    global _pdl1_engine
    if _pdl1_engine is None:
        _pdl1_engine = PDL1InferenceEngine(model_path)
    return _pdl1_engine
