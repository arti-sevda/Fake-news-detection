import streamlit as st
import pickle
import matplotlib.pyplot as plt
import numpy as np

## Load the model
model=pickle.load(open("model.pkl","rb"))
vectorizer=pickle.load(open("vectorizer.pkl","rb"))
cm=pickle.load(open("confusion_matrix.pkl","rb"))

st.title("Fake News Detection")
news=st.text_area("Enter News Text")

if st.button("Check"):
    data=vectorizer.transform([news])
    result=model.predict(data)
    if result[0]==0:
        st.error("Fake News")
    else:
        st.success("Real News")

st.subheader("Confusion Matrix Graph")
fig, ax=plt.subplots()

ax.imshow(cm)

labels=["Fake","Real"]
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))

ax.set_xticklabels(labels)
ax.set_yticklabels(labels)

for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j,i,cm[i,j],ha="center",va="center")

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

st.sidebar.title("About")
st.sidebar.write("Model:PassiveAggressiveClassifier")
st.sidebar.write("Visualization : Confusion Matrix")