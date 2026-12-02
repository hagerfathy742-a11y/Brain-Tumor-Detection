# =====================================================================
# Brain Tumor Detection - CNN Project
# Lecture 5 + Lecture 6
# Preprocessing + Splitting + Training + Evaluation
# =====================================================================

# استيراد Path للتعامل مع مسارات الملفات والفولدرات
from pathlib import Path

# استيراد NumPy للتعامل مع المصفوفات وإجراء العمليات الحسابية
import numpy as np

# استيراد Image لفتح الصور وتعديل ألوانها وأحجامها
from PIL import Image

# استيراد Matplotlib لعرض الصور ورسم الرسوم البيانية
import matplotlib.pyplot as plt


# =====================================================================
# PART 1: PREPROCESSING
# الهدف: تجهيز الصور وتحويلها إلى Arrays مناسبة لتدريب الموديل
# =====================================================================

dataset_dir = Path("dataset")  
# تحديد مسار فولدر الداتا الموجود بجانب ملف Python

classes = ["no_tumor", "tumor"]
# تحديد أسماء الكلاسات الموجودة داخل الداتا
# no_tumor هتاخد Label رقم 0
# tumor هتاخد Label رقم 1

image_size = (64, 64)
# تحديد الحجم الموحد لكل الصور (العرض 64 والارتفاع 64)


images = []
# إنشاء List فاضية لتخزين الصور بعد معالجتها

labels = []
# إنشاء List فاضية لتخزين Labels الخاصة بكل صورة


for label_index, class_name in enumerate(classes):
    # المرور على أسماء الكلاسات
    # enumerate بترجع رقم الكلاس واسمه
    # أول مرة: label_index = 0 و class_name = no_tumor
    # ثاني مرة: label_index = 1 و class_name = tumor

    folder = dataset_dir / class_name
    # تكوين مسار فولدر الكلاس
    # مثال: dataset/no_tumor

    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        # المرور على امتدادات الصور المدعومة
        # النجمة * معناها أي اسم ملف

        for image_path in folder.glob(ext):
            # البحث عن كل الصور التي تطابق الامتداد الحالي داخل الفولدر
            # image_path بيحتوي على مسار الصورة

            try:
                # بداية محاولة معالجة الصورة
                # لو حصل خطأ هننتقل إلى except

                img = Image.open(image_path)
                # فتح الصورة باستخدام Pillow

                img = img.convert("L")
                # تحويل الصورة إلى Grayscale (رمادي)
                # L معناها قناة واحدة للسطوع بدل 3 قنوات RGB

                img = img.resize(image_size)
                # تغيير حجم الصورة إلى 64 × 64
                # عشان كل الصور يكون ليها نفس الأبعاد

                arr = np.array(img, dtype=np.float32)
                # تحويل الصورة إلى NumPy Array
                # float32 معناها تخزين الأرقام كأعداد عشرية

                arr = arr / 255.0
                # Normalization (تطبيع البيانات)
                # قيم البكسلات كانت من 0 إلى 255
                # بعد القسمة هتبقى من 0 إلى 1

                arr = np.expand_dims(arr, axis=-1)
                # إضافة بُعد جديد للقناة في آخر المصفوفة
                # الشكل بيتحول من (64, 64) إلى (64, 64, 1)
                # 1 معناها إن الصورة فيها قناة واحدة Grayscale

                images.append(arr)
                # إضافة الصورة بعد المعالجة إلى List الصور

                labels.append(label_index)
                # إضافة رقم الكلاس الخاص بالصورة
                # بنستخدم نفس label_index عشان كل صورة تاخد التصنيف الصحيح

            except Exception as error:
                # تنفيذ الجزء ده لو حصل خطأ أثناء فتح أو معالجة الصورة

                print("Error:", image_path, error)
                # طباعة مسار الصورة ورسالة الخطأ
                # البرنامج هيكمل معالجة باقي الصور


if not images:
    # التحقق هل تم تحميل أي صور أم لا
    # not images معناها إن الـ List فاضية

    raise ValueError("No images found. Check dataset folders.")
    # إيقاف البرنامج وإظهار رسالة خطأ لو مفيش صور


X = np.array(images, dtype=np.float32)
# تحويل List الصور إلى NumPy Array واحدة
# X هتحتوي على جميع الصور
# الشكل المتوقع: (عدد الصور, 64, 64, 1)

y = np.array(labels, dtype=np.int64)
# تحويل List الـ Labels إلى NumPy Array
# y هتحتوي على أرقام الكلاسات
# 0 = No Tumor
# 1 = Tumor


print("Images Shape:", X.shape)
# طباعة أبعاد مصفوفة الصور للتأكد من شكل الداتا

print("Labels Shape:", y.shape)
# طباعة أبعاد الـ Labels
# لازم عدد الـ Labels يساوي عدد الصور

print("Minimum Pixel:", X.min())
# طباعة أقل قيمة Pixel موجودة في الصور
# المفروض تكون 0 أو قريبة منها

print("Maximum Pixel:", X.max())
# طباعة أكبر قيمة Pixel
# المفروض تكون 1 أو قريبة منها بعد Normalization

print("no_tumor count:", np.sum(y == 0))
# حساب عدد الصور التي تحمل Label رقم 0
# y == 0 بترجع True أو False
# np.sum بتحسب عدد قيم True

print("tumor count:", np.sum(y == 1))
# حساب عدد الصور التي تحمل Label رقم 1


# =====================================================================
# PART 2: DATASET SPLITTING
# الهدف: تقسيم الداتا إلى Training و Validation و Testing
# =====================================================================

from sklearn.model_selection import train_test_split
# استيراد دالة train_test_split لتقسيم الداتا


X_train, X_temp, y_train, y_temp = train_test_split(
    X,                  # مصفوفة الصور
    y,                  # مصفوفة الـ Labels

    test_size=0.30,
    # تخصيص 30% من الداتا للجزء المؤقت
    # والـ 70% المتبقية للتدريب

    random_state=42,
    # تثبيت العشوائية عشان التقسيم يفضل نفسه في كل تشغيل

    stratify=y
    # الحفاظ على نسبة No Tumor و Tumor في التقسيم
)


X_val, X_test, y_val, y_test = train_test_split(
    X_temp,             # الصور الموجودة في الجزء المؤقت
    y_temp,             # الـ Labels الخاصة بالجزء المؤقت

    test_size=0.50,
    # تقسيم الجزء المؤقت إلى نصفين
    # 50% Validation و50% Testing

    random_state=42,
    # تثبيت نفس طريقة التقسيم

    stratify=y_temp
    # الحفاظ على نسبة الكلاسات داخل الجزأين
)


print("Train:", X_train.shape, np.bincount(y_train))
# طباعة شكل بيانات التدريب وعدد الصور في كل كلاس
# bincount بتحسب عدد مرات ظهور كل رقم
# الناتج غالباً بالشكل [عدد No Tumor, عدد Tumor]

print("Val:", X_val.shape, np.bincount(y_val))
# طباعة حجم بيانات Validation وعدد الصور في كل كلاس

print("Test:", X_test.shape, np.bincount(y_test))
# طباعة حجم بيانات Testing وعدد الصور في كل كلاس


# =====================================================================
# PART 3: BUILD CNN MODEL
# الهدف: بناء شبكة CNN لتصنيف صور المخ
# =====================================================================

from tensorflow import keras
# استيراد Keras لبناء وتدريب نموذج الذكاء الاصطناعي

from tensorflow.keras import layers
# استيراد Layers التي هنستخدمها في بناء الشبكة


model = keras.Sequential([
    # إنشاء موديل Sequential
    # يعني الطبقات هتتنفذ بالترتيب واحدة بعد الثانية

    layers.Input(shape=X.shape[1:]),
    # تحديد شكل الصورة الواحدة التي تدخل إلى الموديل
    # X.shape[1:] بتجيب الأبعاد بدون عدد الصور
    # الشكل هنا (64, 64, 1)

    layers.Conv2D(16, 3, activation="relu"),
    # طبقة Convolution
    # 16 = عدد الفلاتر Filters
    # 3 = حجم الفلتر 3×3
    # ReLU بتحول القيم السالبة إلى صفر
    # الطبقة بتتعلم استخراج Features من الصورة

    layers.MaxPooling2D(),
    # تقليل أبعاد الـ Feature Maps
    # بتاخد أكبر قيمة من كل منطقة 2×2 افتراضياً
    # وده بيقلل حجم البيانات والحسابات

    layers.Conv2D(32, 3, activation="relu"),
    # طبقة Convolution ثانية تحتوي على 32 Filter
    # بتتعلم Features أكثر تعقيداً

    layers.MaxPooling2D(),
    # تقليل أبعاد البيانات مرة ثانية

    layers.Flatten(),
    # تحويل الـ Feature Maps إلى Vector واحد طويل
    # عشان نقدر ندخله إلى Dense Layers

    layers.Dense(64, activation="relu"),
    # طبقة Fully Connected تحتوي على 64 Neurons
    # بتتعلم العلاقات بين الـ Features المستخرجة

    layers.Dense(1, activation="sigmoid")
    # طبقة الإخراج Output Layer
    # تحتوي على Neuron واحد لأن عندنا Binary Classification
    # Sigmoid بتطلع قيمة من 0 إلى 1
    # قيمة أكبر من 0.5 تعني Tumor
    # قيمة أقل من أو تساوي 0.5 تعني No Tumor

])


model.summary()
# طباعة ملخص الموديل
# بيعرض الطبقات وأبعاد المخرجات وعدد Parameters


# =====================================================================
# PART 4: COMPILE MODEL
# الهدف: تحديد إعدادات وطريقة تدريب الموديل
# =====================================================================

model.compile(
    # تجهيز الموديل للتدريب

    optimizer="adam",
    # Adam هي خوارزمية بتحدث أوزان الموديل أثناء التدريب
    # بهدف تقليل قيمة الخطأ

    loss="binary_crossentropy",
    # دالة حساب الخطأ المناسبة لتصنيف فئتين
    # Binary Classification

    metrics=["accuracy"]
    # تحديد Accuracy كمقياس لمتابعة أداء الموديل
)


# =====================================================================
# PART 5: TRAIN MODEL
# الهدف: تدريب الموديل باستخدام بيانات Training
# =====================================================================

history = model.fit(
    # بدء عملية التدريب وتخزين نتائجها في history

    X_train,
    # صور التدريب

    y_train,
    # التصنيفات الصحيحة لصور التدريب

    validation_data=(X_val, y_val),
    # بيانات Validation لمتابعة أداء الموديل بعد كل Epoch
    # الموديل لا يحدث أوزانه باستخدام بيانات Validation

    epochs=10,
    # عدد مرات مرور الموديل على بيانات التدريب بالكامل
    # هنا هيتدرب 10 مرات

    batch_size=32
    # عدد الصور المستخدمة في كل Training Batch
    # يعني الموديل بيتعلم من 32 صورة في كل خطوة تدريب
)


# =====================================================================
# PART 6: MODEL EVALUATION - ACCURACY
# الهدف: تقييم الموديل باستخدام بيانات الاختبار
# =====================================================================

test_loss, test_acc = model.evaluate(X_test, y_test)
# تقييم الموديل على بيانات Test التي لم يستخدمها في التدريب
# بيرجع قيمتين:
# test_loss = قيمة الخطأ
# test_acc = نسبة Accuracy

print("Test Loss:", test_loss)
# طباعة قيمة الخطأ على بيانات الاختبار

print("Test Accuracy:", test_acc)
# طباعة دقة الموديل على بيانات الاختبار


# =====================================================================
# PART 7: TRAINING HISTORY
# الهدف: رسم ومقارنة Accuracy أثناء التدريب
# =====================================================================

plt.plot(history.history["accuracy"], label="train")
# رسم Accuracy الخاصة ببيانات Training في كل Epoch

plt.plot(history.history["val_accuracy"], label="validation")
# رسم Accuracy الخاصة ببيانات Validation في كل Epoch

plt.xlabel("Epoch")
# تسمية المحور الأفقي بعدد Epochs

plt.ylabel("Accuracy")
# تسمية المحور الرأسي بقيمة Accuracy

plt.title("Training vs Validation Accuracy")
# وضع عنوان للرسم البياني

plt.legend()
# عرض أسماء الخطوط في الرسم (Train و Validation)

plt.show()
# عرض الرسم البياني على الشاشة


# =====================================================================
# PART 8: PREDICTIONS
# الهدف: استخراج توقعات الموديل على صور الاختبار
# =====================================================================

y_pred_prob = model.predict(X_test)
# استخدام الموديل للتنبؤ بصور الاختبار
# الناتج احتمالات بين 0 و1
# مثال: 0.85 معناها إن الموديل أعطى احتمالاً قدره 85% للفئة Tumor

y_pred = (y_pred_prob > 0.5).astype(int).flatten()
# تحويل الاحتمالات إلى Labels باستخدام Threshold = 0.5
# لو الاحتمال أكبر من 0.5 الناتج = 1 (Tumor)
# لو أقل من أو يساوي 0.5 الناتج = 0 (No Tumor)
# astype(int) لتحويل القيم إلى أعداد صحيحة
# flatten() لتحويل شكل الناتج إلى Array أحادية البعد


print("Actual Labels:", y_test[:10])
# طباعة أول 10 Labels حقيقية من بيانات الاختبار
# :10 معناها أول 10 عناصر

print("Predicted Labels:", y_pred[:10])
# طباعة أول 10 توقعات للموديل للمقارنة مع القيم الحقيقية


# =====================================================================
# PART 9: CONFUSION MATRIX
# الهدف: مقارنة التوقعات بالنتائج الحقيقية
# =====================================================================

from sklearn.metrics import confusion_matrix
# استيراد دالة حساب Confusion Matrix من Scikit-learn

cm = confusion_matrix(y_test, y_pred)
# مقارنة الـ Labels الحقيقية بالتوقعات
# y_test = Actual
# y_pred = Predicted
# الناتج مصفوفة 2×2

print("Confusion Matrix:")
# طباعة عنوان المصفوفة

print(cm)
# طباعة قيم Confusion Matrix
# الترتيب في حالتنا:
# [[TN, FP],
#  [FN, TP]]
#
# TN = توقع No Tumor بشكل صحيح
# FP = توقع Tumor رغم عدم وجود ورم
# FN = وجود ورم لكن الموديل لم يكتشفه
# TP = اكتشاف الورم بشكل صحيح


# =====================================================================
# PART 10: DRAW CONFUSION MATRIX
# الهدف: رسم المصفوفة بشكل مرئي
# =====================================================================

plt.imshow(cm)
# تحويل Confusion Matrix إلى صورة مرئية بألوان مختلفة

plt.title("Confusion Matrix")
# وضع عنوان للرسم

plt.xlabel("Predicted")
# تسمية المحور الأفقي بالتوقعات

plt.ylabel("Actual")
# تسمية المحور الرأسي بالنتائج الحقيقية


plt.xticks(
    [0, 1],
    ["No Tumor", "Tumor"]
)
# تحديد أسماء الفئات على المحور الأفقي
# 0 = No Tumor
# 1 = Tumor


plt.yticks(
    [0, 1],
    ["No Tumor", "Tumor"]
)
# تحديد أسماء الفئات على المحور الرأسي


for i in range(2):
    # المرور على الصفوف: 0 و1

    for j in range(2):
        # المرور على الأعمدة: 0 و1

        plt.text(
            j,              # موقع النص على المحور الأفقي
            i,              # موقع النص على المحور الرأسي

            cm[i, j],       # القيمة الموجودة في الخانة الحالية

            ha="center",    # جعل النص في المنتصف أفقياً

            va="center"     # جعل النص في المنتصف رأسياً
        )


plt.colorbar()
# إضافة شريط ألوان يوضح القيم الموجودة في المصفوفة

plt.show()
# عرض رسم Confusion Matrix


# =====================================================================
# PART 11: CLASSIFICATION REPORT
# الهدف: حساب Precision و Recall و F1-Score
# =====================================================================

from sklearn.metrics import classification_report
# استيراد دالة استخراج تقرير تقييم التصنيف


report = classification_report(
    # حساب مقاييس تقييم النموذج

    y_test,
    # التصنيفات الحقيقية

    y_pred,
    # التصنيفات التي توقعها الموديل

    target_names=["No Tumor", "Tumor"],
    # تحديد أسماء الكلاسات بدلاً من عرض الأرقام 0 و1

    zero_division=0
    # لو حصلت قسمة على صفر في أحد المقاييس
    # نعرض 0 بدلاً من ظهور تحذير أو قيمة غير معرفة

)


print("Classification Report:")
# طباعة عنوان التقرير

print(report)
# عرض Precision و Recall و F1-Score و Support لكل كلاس
# Precision: من التوقعات الإيجابية، كام توقع كان صحيحاً؟
# Recall: من الحالات الإيجابية الحقيقية، كام حالة اكتشفها الموديل؟
# F1-Score: مقياس يجمع بين Precision و Recall
# Support: عدد العينات الحقيقية الموجودة في كل كلاس


# =====================================================================
# PROJECT END - LECTURE 6
# =====================================================================





# Preprocessing: تجهيز الصور قبل التدريب

# Normalization: تحويل قيم البكسلات من 0–255 إلى 0–1

# Label: الرقم الذي يمثل نوع الصورة

# Train: بيانات يتعلم منها الموديل

# Validation: بيانات نتابع بها أداء الموديل أثناء التدريب

# Test: بيانات نختبر بها الموديل بعد التدريب

# Epoch: مرور كامل على بيانات التدريب

# Batch Size: عدد الصور في خطوة التدريب

# CNN: شبكة عصبية متخصصة في معالجة الصور

# Prediction: توقع الموديل

# Threshold: الحد الذي نحول عنده الاحتمال إلى تصنيف

# Confusion Matrix: مصفوفة توضح التوقعات الصحيحة والخاطئة


# TN (True Negative) = 22
# الموديل توقع No Tumor والصورة فعلًا بدون ورم.

# FP (False Positive) = 2
# الموديل توقع Tumor، لكن الصورة في الحقيقة No Tumor.

# FN (False Negative) = 0
# الموديل توقع No Tumor، لكن الصورة في الحقيقة Tumor.
# يعني لم يصنف أي صورة مصابة بالورم على أنها سليمة.

# TP (True Positive) = 14
# الموديل توقع Tumor والصورة فعلًا فيها ورم.