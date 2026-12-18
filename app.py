import pandas as pd
import streamlit as st

from model import FEATURE_COLUMNS, train_and_evaluate

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")
st.title("❤️ نظام التنبؤ بأمراض القلب")
st.caption("مشروع تعليمي لتطبيق خوارزمية K-Nearest Neighbors (KNN)")


@st.cache_resource
def get_model():
    return train_and_evaluate()


try:
    model, metrics = get_model()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

with st.expander("معلومات عن أداء النموذج", expanded=True):
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy على بيانات الاختبار", f"{metrics['accuracy'] * 100:.1f}%")
    col2.metric("F1-score على بيانات الاختبار", f"{metrics['f1']:.3f}")
    col3.metric("أفضل قيمة K", metrics["best_k"])
    st.caption(
        f"تم تنظيف البيانات من الصفوف المتطابقة، ثم اختيار K باستخدام "
        f"5-fold cross-validation على بيانات التدريب فقط. عدد الصفوف بعد التنظيف: "
        f"{metrics['dataset_size']}."
    )
    st.write("Confusion matrix (actual rows × predicted columns):")
    st.dataframe(
        pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Actual: No disease", "Actual: Disease"],
            columns=["Predicted: No disease", "Predicted: Disease"],
        ),
        use_container_width=True,
    )

st.sidebar.header("أدخل بيانات الحالة")
st.sidebar.caption("القيم المدخلة تجربة للنموذج وليست بديلًا عن الفحص الطبي.")

with st.sidebar.form("prediction_form"):
    age = st.slider("العمر", 20, 100, 50)
    sex_label = st.radio("الجنس", ["ذكر", "أنثى"], horizontal=True)
    cp_label = st.selectbox(
        "نوع ألم الصدر",
        ["نموذجي (0)", "غير نمطي (1)", "ألم غير ذبحي (2)", "بدون أعراض (3)"],
    )
    trestbps = st.slider("ضغط الدم أثناء الراحة (trestbps)", 90, 200, 120)
    chol = st.slider("الكوليسترول (chol)", 100, 600, 200)
    fbs_label = st.radio("سكر صائم أعلى من 120؟", ["نعم", "لا"], horizontal=True)
    restecg_label = st.selectbox(
        "نتيجة تخطيط القلب أثناء الراحة",
        ["طبيعي (0)", "تغيرات ST-T (1)", "تضخم البطين (2)"],
    )
    thalach = st.slider("أقصى معدل لضربات القلب (thalach)", 70, 220, 150)
    exang_label = st.radio("ذبحة بسبب التمرين؟", ["نعم", "لا"], horizontal=True)
    oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0, 0.1)
    slope_label = st.selectbox("ميل ST (slope)", ["صاعد (0)", "مستوٍ (1)", "هابط (2)"])
    ca = st.selectbox("عدد الأوعية الرئيسية (ca)", [0, 1, 2, 3, 4])
    thal_label = st.selectbox(
        "نتيجة Thal",
        ["غير محدد (0)", "طبيعي (1)", "عيب ثابت (2)", "عيب قابل للعكس (3)"],
    )
    submitted = st.form_submit_button(
        "توقع نتيجة النموذج", type="primary", use_container_width=True
    )

if submitted:
    values = [[
        age, 1 if sex_label == "ذكر" else 0, int(cp_label[-2]), trestbps, chol,
        1 if fbs_label == "نعم" else 0, int(restecg_label[-2]), thalach,
        1 if exang_label == "نعم" else 0, oldpeak, int(slope_label[-2]), ca,
        int(thal_label[-2]),
    ]]
    input_data = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    prediction = int(model.predict(input_data)[0])
    scores = model.predict_proba(input_data)[0]
    score = float(scores[list(model.classes_).index(prediction)])

    st.subheader("نتيجة النموذج")
    if prediction == 1:
        st.warning("النموذج صنّف بيانات الإدخال ضمن فئة وجود مرض بالقلب.")
    else:
        st.success("النموذج صنّف بيانات الإدخال ضمن فئة عدم وجود مرض بالقلب.")
    st.metric("درجة ثقة النموذج في تصنيفه", f"{score * 100:.1f}%")
    st.caption(
        "هذه الدرجة ناتجة عن النموذج وليست احتمالًا طبيًا موثوقًا أو تشخيصًا. "
        "لا تستخدم النتيجة لاتخاذ قرار علاجي؛ استشر طبيبًا مختصًا."
    )

st.divider()
st.caption(
    "تنبيه طبي: هذا التطبيق نموذج تجريبي/تعليمي فقط، ولا يُستخدم للتشخيص "
    "أو تقييم المخاطر الصحية أو استبدال رأي الطبيب."
)
