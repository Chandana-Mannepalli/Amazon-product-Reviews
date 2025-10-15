
from tkinter import *
from tkinter import filedialog
from tkinter import filedialog, messagebox
import plotly.express as px
from textblob import TextBlob
import plotly.graph_objects as go

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
from PIL import Image, ImageTk
from wordcloud import WordCloud
from nltk.corpus import stopwords
import re
import matplotlib.pyplot as plt
import io
from wordcloud import WordCloud
#import re
import matplotlib.pyplot as plt
from nltk.corpus import stopwords

main = Tk()
main.title("Sentiment Analysis on Large Scale Amazon Product Reviews")
main.geometry("1600x900")



font = ('times', 16, 'bold')
title = Label(main, text='Sentiment Analysis on Large Scale Amazon Product Reviews', font=("times"))
title.config(bg='Dark Blue', fg='white')
title.config(font=font)
title.config(height=3, width=145)
title.place(x=0, y=5)


font1 = ('times', 13, 'bold')
navbar_frame = Frame(main, bg="gray")
navbar_frame.place(x=0, y=80, width=1300, height=100)
canvas = Canvas(main, width=1400, height=500)
canvas.place(x=50, y=250)

# Configure grid layout for navbar_frame
navbar_frame.grid_columnconfigure(0, weight=1)
navbar_frame.grid_columnconfigure(1, weight=1)
navbar_frame.grid_columnconfigure(2, weight=1)
navbar_frame.grid_columnconfigure(3, weight=1)
navbar_frame.grid_columnconfigure(4, weight=1)

def dummy_function():
    pass


def upload():
    global filename, df
    filename = filedialog.askopenfilename(initialdir="dataset")
    pathlabel.config(text=filename)

    df = pd.read_csv(filename)
    df.replace('?', np.nan, inplace=True)
    df.fillna(df.mode().iloc[0], inplace=True)

    text.delete('1.0', END)
    text.insert(END, 'Dataset loaded\n')
    text.insert(END, "Dataset Size: " + str(len(df)) + "\n\n")
    text.insert(END, "Top rows of the dataset:\n")
    text.insert(END, df.head().to_string(index=False))

def least_reviews():
    global df
    if 'df' not in globals():
        text.delete('1.0', END)
        text.insert(END, "Dataset not uploaded. Please upload a dataset first.")
        return

    df1 = pd.DataFrame(df.groupby('brand')['asin'].count().reset_index())
    df1.columns = ['brand', 'count']
    sort_df = df1.sort_values(['count'], ascending=True)

    fig = px.bar(sort_df.iloc[:5, :], y='brand', x='count', orientation='h', color='count')
    fig.update_layout(title_text='Top 5 Brands with Least Number of Reviews', title_x=0.5, template='plotly_dark')
    fig.show()

def most_reviews():
    global df
    if 'df' not in globals():
        text.delete('1.0', END)
        text.insert(END, "Dataset not uploaded. Please upload a dataset first.")
        return

    df1 = pd.DataFrame(df.groupby('brand')['asin'].count().reset_index())
    df1.columns = ['brand', 'count']
    sort_df = df1.sort_values(['count'], ascending=True)

    brand = sort_df.iloc[-5:, :]['brand'].tolist()
    count = sort_df.iloc[-5:, :]['count'].tolist()

    fig = go.Figure(data=[go.Table(header=dict(values=['Brand', 'Number of Reviews'],
                                               fill_color='blue', height=30),
                                   cells=dict(values=[brand, count], height=30))])
    fig.update_layout(title_text='Top 5 Brands with Most Number of Reviews', title_x=0.5, template='plotly_dark')
    fig.show()

def Frequent_words():
    global df
    if 'df' not in globals():
        text.delete('1.0', END)
        text.insert(END, "Dataset not uploaded. Please upload a dataset first.")
        return

    stop_words = stopwords.words('english')
    corpus = []
    for i in range(0, len(df)):
        text = re.sub('[^a-zA-Z]', ' ', df['review'][i])
        text = text.lower().split()
        text = [word for word in text if not word in stop_words]
        text = ' '.join(text)
        corpus.append(text)

    word_cloud = WordCloud(width=800, height=600, colormap='RdYlGn', margin=0,
                           max_words=200, min_word_length=4, max_font_size=120,
                           background_color='black').generate(' '.join(corpus))

    plt.figure(figsize=(10, 10))
    plt.imshow(word_cloud, interpolation='gaussian')
    plt.axis('off')
    plt.show()

def distribution_of_ratings():
    global df
    if 'df' not in globals():
        text.delete('1.0', END)
        text.insert(END, "Dataset not uploaded. Please upload a dataset first.")
        return

    rating_df = pd.DataFrame(df['rating'].value_counts().reset_index())
    rating_df.columns = ['rating', 'count']

    fig = px.bar(rating_df, x='rating', y='count', color_discrete_sequence=['purple'])
    fig.update_layout(title_text='Distribution of Ratings', title_x=0.5, template='plotly_dark')
    fig.show()

def proportion_of_sentiments():
    global df
    if 'df' not in globals():
        text.delete('1.0', END)
        text.insert(END, "Dataset not uploaded. Please upload a dataset first.")
        return

    def polarity(text):
        return TextBlob(text).sentiment.polarity

    df['polarity_score'] = df['review'].apply(lambda x: polarity(x))

    def sentiment(x):
        if x < 0:
            return 'negative'
        elif x == 0:
            return 'neutral'
        else:
            return 'positive'

    df['polarity'] = df['polarity_score'].map(lambda x: sentiment(x))

    fig = go.Figure(data=[go.Pie(labels=df['polarity'].value_counts().index.tolist(),
                                 values=df['polarity'].value_counts().tolist(),
                                 marker=dict(colors=['#006400', '#8B0000', '#add8e6']))])
    fig.update_layout(title_text='Proportion of Sentiments', title_x=0.5, template='plotly_dark')
    fig.show()

def sentiment_prediction():
    def submit_input():
        message = input_message.get("1.0", "end-1c").strip()

        if not message:
            messagebox.showerror("Error", "Please enter a message.")
            return

        positive_words = ["good", "happy", "love", "amazing", "great", "wonderful"]
        negative_words = ["bad", "sad", "hate", "terrible", "awful", "horrible"]
        neutral_words = ["ok", "fine", "average", "normal", "acceptable"]

        message_words = re.findall(r'\w+', message.lower())

        positive_count = sum(1 for word in message_words if word in positive_words)
        negative_count = sum(1 for word in message_words if word in negative_words)
        neutral_count = sum(1 for word in message_words if word in neutral_words)

        if positive_count > negative_count and positive_count > neutral_count:
            sentiment = "Positive"
        elif negative_count > positive_count and negative_count > neutral_count:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        text.delete('1.0', END)
        text.insert(END, f"Predicted Sentiment: {sentiment}\n")

    sentiment_window = Toplevel(main)
    sentiment_window.title("Sentiment Prediction")
    sentiment_window.geometry("400x300")

    label = Label(sentiment_window, text="Enter your message:", font=("times", 14))
    label.pack(pady=10)

    input_message = Text(sentiment_window, height=4, width=40, font=("times", 12))
    input_message.pack(pady=10)

    submit_button = Button(sentiment_window, text="Submit", font=("times", 12), command=submit_input)
    submit_button.pack(pady=10)

text = Text(main, height=20, width=120)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50, y=200)
font1 = ('times', 12, 'bold')
text.config(font=font1)

pathlabel = Label(main, text="", font=('times', 12, 'bold'), bg='#32d1a7', fg='black')
pathlabel.place(x=50, y=600)

# Buttons
uploadButton = Button(navbar_frame, text="Upload Dataset", command=upload, bg="sky blue", width=15)
uploadButton.grid(row=0, column=0, padx=10, pady=10)
uploadButton.config(font=font1)

splitButton = Button(navbar_frame, text="Least Reviews", command=least_reviews, bg="light green", width=15)
splitButton.grid(row=0, column=1, padx=10, pady=10)
splitButton.config(font=font1)

adaboostButton = Button(navbar_frame, text="Most Reviews", command=most_reviews, bg="lightgrey", width=15)
adaboostButton.grid(row=0, column=2, padx=10, pady=10)
adaboostButton.config(font=font1)

dtButton = Button(navbar_frame, text="Frequent words", command=Frequent_words, bg="pink", width=15)
dtButton.grid(row=0, column=3, padx=10, pady=10)
dtButton.config(font=font1)



baggingButton = Button(navbar_frame, text="Proportion of Sentiments", command=proportion_of_sentiments, bg="lightgreen", width=15)
baggingButton.grid(row=1, column=0, padx=10, pady=10)
baggingButton.config(font=font1)

gbButton = Button(navbar_frame, text="Distribution of Ratings", command=distribution_of_ratings, bg="yellow", width=15)
gbButton.grid(row=0, column=4, padx=10, pady=10)
gbButton.config(font=font1)

predictButton = Button(navbar_frame, text="Sentiment Prediction", command=sentiment_prediction, bg="skyblue", width=15)
predictButton.grid(row=1, column=1, padx=10, pady=10)
predictButton.config(font=font1)

main.mainloop()
