import pandas as pd  
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.linear_model import LogisticRegression
import streamlit as st
st.title("   Fake News Detector")
st.header("Enter the Description of the News")
df = pd.read_excel("Fake.csv.xlsx")
fd = pd.read_csv("True.csv")
def Nlp():

 texts = pd.concat([df["text"],fd["text"]]).astype(str)
 labels =pd.concat([df["label"],fd["labels"]]).astype(int)
 tokenizer = Tokenizer(num_words =5000,oov_token ="<oov>")
 tokenizer.fit_on_texts(texts)
 sequences = tokenizer.texts_to_sequences(texts)
 pad_1 =tokenizer.sequences_to_matrix(sequences,mode="count")
 model = LogisticRegression(max_iter=3000)
 y = labels.values
 model.fit(pad_1,y)
 return model,tokenizer
with st.form("Fake News Description"):
 news = st.text_area("Enter the News :")
 submit= st.form_submit_button("Classify")
model,tokenizer = Nlp() 
if submit:
 seq = tokenizer.texts_to_sequences([news])
 news_vec = tokenizer.sequences_to_matrix(seq,mode="count")
 prediction = model.predict(news_vec)
 st.header("Classification")
 if prediction[0] == 0:
     st.text_area("Output","Fake News")
 else:
     st.text_area("Output","Real News")
else:
    print("Click the classify button to Classify the News")

     
