from django.shortcuts import render
from django.conf import settings
from .forms import ImageUploadForm
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
from io import BytesIO
import h5py
import os

# VGG16のモデルは大きいので、最初の判定のときに1回だけ読み込んで使い回す
model = None


def get_model():
    global model
    if model is None:
        model_path = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'vgg16.h5')
        # TensorFlowは日本語を含むフォルダ名を読めないため、Python側でファイルを開いてから渡す
        with open(model_path, 'rb') as f:
            with h5py.File(f, 'r') as h5:
                model = load_model(h5)
    return model


def predict(request):
    if request.method == 'GET':
        form = ImageUploadForm()
        return render(request, 'home.html', {'form': form})
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            img_file = form.cleaned_data['image']
            img_file = BytesIO(img_file.read())
            # VGG16の入力形式（サンプル数 × 縦224 × 横224 × チャネル数3）に合わせて前処理する
            img = load_img(img_file, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = img_array.reshape((1, 224, 224, 3))
            img_array = preprocess_input(img_array)
            # 1000カテゴリそれぞれの確率から、上位5カテゴリを取り出す
            result = get_model().predict(img_array)
            top5 = decode_predictions(result, top=5)[0]
            predictions = [
                {'rank': i + 1, 'label': label, 'probability': round(float(prob) * 100, 2)}
                for i, (_, label, prob) in enumerate(top5)
            ]
            img_data = request.POST.get('img_data')
            return render(request, 'home.html', {'form': form, 'predictions': predictions, 'img_data': img_data})
        else:
            form = ImageUploadForm()
            return render(request, 'home.html', {'form': form})
