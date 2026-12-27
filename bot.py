import os
import sys
import twitchio
from twitchio.ext import commands
import csv

from moderation.classifier import DATA_FILE, load_data, preprocess_text, train
from moderation.prediction import BANNABLE, LABELS, predict_label

IRC_TOKEN = os.environ.get('IRC_TOKEN')
BOT_NICK = os.environ.get('BOT_NICK')
BOT_PREFIX = os.environ.get('BOT_PREFIX')
CHANNEL = os.environ.get('CHANNEL')

# Function to append data to CSV file
def append_to_csv(data, filename):
    with open(filename, mode='a', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(data)

# Create a Twitch client
class Bot(commands.Bot):
    def __init__(self, vectorizer, model):
        super().__init__(token=IRC_TOKEN, prefix='!', initial_channels=[CHANNEL])
        self.vectorizer = vectorizer
        self.model = model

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
            message_vectorized = self.vectorizer.transform([preprocessed_message])

            # Use the trained model to predict
            prediction = predict_label(self.model, message_vectorized)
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
                    append_to_csv([author, content, 1], DATA_FILE)
                    print(f"Deleted message from {author} as it was deemed bannable.")
                else:
                    # Append the message to the CSV file with the banned label
                    append_to_csv([author, content, 1], DATA_FILE)
                    print("Message ID not found.")
            else:
                # Append the message to the CSV file with the unbanned label
                append_to_csv([author, content, 0], DATA_FILE)
                print("Message is allowed.")

        except Exception as e:
            print(f"An error occurred: {e}")

    @commands.command()
    async def hello(self, ctx: commands.Context):
        await ctx.send(f'Hello {ctx.author.name}!')

def main():
    if not IRC_TOKEN or not CHANNEL:
        sys.exit("IRC_TOKEN and CHANNEL must be set to connect to Twitch.\n"
                 "To test the model without a token, run web.py instead.")
    # Train the model on the labelled CSV data
    print("Loading CSV data...")
    vectorizer, model = train(load_data())
    Bot(vectorizer, model).run()


if __name__ == '__main__':
    main()
