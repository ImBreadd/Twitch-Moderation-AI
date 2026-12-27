import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils import resample
import re
import twitchio
from twitchio.ext import commands
from sklearn.utils import resample
import csv

from prediction import BANNABLE, LABELS, predict_label

IRC_TOKEN = os.environ.get('IRC_TOKEN')
BOT_NICK = os.environ.get('BOT_NICK')
BOT_PREFIX = os.environ.get('BOT_PREFIX')
CHANNEL = os.environ.get('CHANNEL')

#Load and Preprocess Data
def preprocess_text(text):
    # Check if text is empty
    if not text.strip():
        return ""  # Return empty string
    # Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', '', text)
    # Convert text to lowercase
    text = text.lower()
    return text

# Load CSV data
print("Loading CSV data...")
df = pd.read_csv('twitch_chat_data.csv', usecols=['user_name', 'message', 'banned'])

# Remove unnamed column
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

# Handle missing values
df.dropna(inplace=True)

# Filter out empty documents
df = df[df['message'] != ""]

# Separate majority and minority classes
df_majority = df[df['banned'] == 0]
df_minority = df[df['banned'] == 1]

# Upsample minority class
df_minority_upsampled = resample(df_minority,
                                 replace=True,     # sample with replacement
                                 n_samples=len(df_majority),    # to match majority class
                                 random_state=42)  # reproducible results

# Combine majority class with upsampled minority class
df_upsampled = pd.concat([df_majority, df_minority_upsampled])

# Split data into features (X) and target variable (y)
X_upsampled = df_upsampled['message']
y_upsampled = df_upsampled['banned']

#Train model
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X_upsampled)

# Train model
model = MultinomialNB()
model.fit(X_vectorized, y_upsampled)

# Function to append data to CSV file
def append_to_csv(data, filename):
    with open(filename, mode='a', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(data)

# Create a Twitch client
class Bot(commands.Bot):
    def __init__(self):
        super().__init__(token=IRC_TOKEN, prefix='!', initial_channels=[CHANNEL])

    #async def delete_message(self, content):
        #chatter = twitchio.PartialUser(channel=CHANNEL, name=BOT_NICK)
        #await chatter.send(content)
    # Event handler for new messages
    async def event_message(self, message):
        try:
            if message is None:
                print("Received None message.")
                return
            if message.author is None:
                print("Message author is None.")
                return

            content = message.content
            author = message.author.name
            if author is None:
                print("Author name is None.")
                return

            print(f"Received message: {content} from {author}")

            # Preprocess incoming message
            preprocessed_message = preprocess_text(content)
            print(f"Preprocessed message: {preprocessed_message}")

            # Vectorize incoming message
            message_vectorized = vectorizer.transform([preprocessed_message])

            # Use the trained model to predict
            prediction = predict_label(model, message_vectorized)
            print(f"Prediction: {prediction} ({LABELS[prediction]})")

            # Take action based on prediction
            if prediction == BANNABLE:
                # Delete the bannable message
                message_id = message.tags.get('id', None)
                if message_id is not None:
                    # Append the message to the CSV file with the banned label

                    #await self.delete_message(f"/delete {message_id}")
                    await self._http.delete_chat_messages(
                        IRC_TOKEN, CHANNEL,   )
                    append_to_csv([author, content, 1], 'twitch_chat_data.csv')
                    print(f"Deleted message from {author} as it was deemed bannable.")
                else:
                    # Append the message to the CSV file with the banned label
                    append_to_csv([author, content, 1], 'twitch_chat_data.csv')
                    print("Message ID not found.")
            else:
                # Append the message to the CSV file with the unbanned label
                append_to_csv([author, content, 0], 'twitch_chat_data.csv')
                print("Message is allowed.")

        except Exception as e:
            print(f"An error occurred: {e}")

    @commands.command()
    async def hello(self, ctx: commands.Context):
        await ctx.send(f'Hello {ctx.author.name}!')

bot = Bot()
bot.run()