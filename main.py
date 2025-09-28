import os
import re
import emoji
import pandas as pd
from googleapiclient.discovery import build
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator
import matplotlib.pyplot as plt
import seaborn as sns
from config import YOUTUBE_API_KEY, YOUTUBE_API_SERVICE_NAME, YOUTUBE_API_VERSION

def get_youtube_comments(video_id: str, api_key: str, max_comments: int = 1000) -> list:
    try:
        # Build the YouTube API service object using the API key
        youtube = build(
            YOUTUBE_API_SERVICE_NAME,
            YOUTUBE_API_VERSION,
            developerKey=api_key
        )
    except Exception as e:
        print(f"Error building YouTube service: {e}")
        return []
    
    comments = []
    next_page_token = None
    fetched_count = 0

    print(f"Attempting to fetch comments for video ID: {video_id}...")

    while True:
        try:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                textFormat="plainText",
                maxResults=100, # Maximum allowed per API call for commentThreads.list
                pageToken=next_page_token
            )
            response = request.execute()

            for item in response.get('items', []):
                # Extract the top-level comment text
                comment_text = item['snippet']['topLevelComment']['snippet']['textDisplay']
                comments.append(comment_text)
                fetched_count += 1
                if fetched_count >= max_comments:
                    break # Stop if max_comments limit is reached

            next_page_token = response.get('nextPageToken')

            # Break loop if no more pages or max_comments limit is hit
            if not next_page_token or fetched_count >= max_comments:
                break
        except Exception as e:
            print(f"Error fetching comments: {e}")
            break # Exit loop on error
    
    print(f"Successfully fetched {len(comments)} comments.")
   # print(comments)
    return comments


def preprocess_text(text: str) -> str:
    """
    Cleans and preprocesses text for sentiment analysis.
    Steps: lowercase, remove URLs, remove emojis, remove mentions/hashtags,
           remove punctuation, remove numbers, strip whitespace.
    
    Args:
        text (str): The input text comment.

    Returns:
        str: The cleaned text.
    """
    text = text.lower() # Convert to lowercase
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE) # Remove URLs
    text = emoji.replace_emoji(text, '') # Remove emojis
    text = re.sub(r'\@\w+|\#', '', text) # Remove mentions (@username) and hashtags (#tag)
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation (keeps letters, numbers, and whitespace)
    text = re.sub(r'\d+', '', text) # Remove numbers
    text = text.strip() # Remove leading/trailing whitespace
    return text

def analyze_sentiment(comments_data: list) -> pd.DataFrame:
    """
    Performs sentiment analysis on a list of original and preprocessed comments using VADER.

    Args:
        comments_data (list): A list of tuples, where each tuple is
                              (original_comment, preprocessed_comment).

    Returns:
        pd.DataFrame: A DataFrame containing original comments, preprocessed comments,
                      VADER scores (neg, neu, pos, compound), and assigned sentiment labels.
    """
    analyzer = SentimentIntensityAnalyzer()
    
    sentiment_results = []
    for original_comment, preprocessed_comment in comments_data:
        if not preprocessed_comment: # Skip if preprocessing resulted in an empty string
            continue

        vs = analyzer.polarity_scores(preprocessed_comment)
        
        # Determine sentiment label based on compound score
        sentiment = 'Neutral'
        if vs['compound'] >= 0.05:
            sentiment = 'Positive'
        elif vs['compound'] <= -0.05:
            sentiment = 'Negative'
        
        sentiment_results.append({
            'original_comment': original_comment,
            'preprocessed_comment': preprocessed_comment,
            'neg': vs['neg'],
            'neu': vs['neu'],
            'pos': vs['pos'],
            'compound': vs['compound'],
            'sentiment': sentiment
        })
    
    return pd.DataFrame(sentiment_results)

def visualize_sentiment(df: pd.DataFrame):
    """
    Generates and displays sentiment distribution and lists top/bottom comments.

    Args:
        df (pd.DataFrame): DataFrame containing sentiment analysis results.
    """
    if df.empty:
        print("No data to visualize.")
        return

    # Plot sentiment distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='sentiment', data=df, palette='viridis', order=['Positive', 'Neutral', 'Negative'])
    plt.title('Sentiment Distribution of YouTube Comments')
    plt.xlabel('Sentiment')
    plt.ylabel('Number of Comments')
    plt.show()

    # Display top 5 most positive comments
    print("\n--- Top 5 Most Positive Comments ---")
    top_positive = df[df['sentiment'] == 'Positive'].sort_values(by='compound', ascending=False).head(5)
    for i, row in top_positive.iterrows():
        print(f"Score: {row['compound']:.2f} | Comment: {row['original_comment']}")

    # Display top 5 most negative comments
    print("\n--- Top 5 Most Negative Comments ---")
    top_negative = df[df['sentiment'] == 'Negative'].sort_values(by='compound', ascending=True).head(5)
    for i, row in top_negative.iterrows():
        print(f"Score: {row['compound']:.2f} | Comment: {row['original_comment']}")

def get_video_metadata(video_id: str, api_key: str) -> dict:
    """
    Fetches video and channel metadata for a given video ID.

    Args:
        video_id (str): The ID of the YouTube video.
        api_key (str): Your YouTube Data API key.

    Returns:
        dict: A dictionary containing video and channel metadata.
    """
    try:
        youtube = build(YOUTUBE_API_SERVICE_NAME, YOUTUBE_API_VERSION, developerKey=api_key)
        
        # Make the API call to get video details
        video_request = youtube.videos().list(
            part="snippet,statistics",
            id=video_id
        )
        video_response = video_request.execute()

        metadata = {}
        if video_response.get('items'):
            video_item = video_response['items'][0]
            
            # Extract video details
            snippet = video_item['snippet']
            statistics = video_item['statistics']
            
            metadata['title'] = snippet['title']
            metadata['description'] = snippet['description']
            metadata['tags'] = snippet.get('tags', []) # Use .get() to handle videos with no tags
            metadata['category'] = snippet['categoryId']
            
            # Extract statistics
            metadata['view_count'] = int(statistics.get('viewCount', 0))
            metadata['like_count'] = int(statistics.get('likeCount', 0))
            metadata['comment_count'] = int(statistics.get('commentCount', 0))
            
            # Get channel details
            channel_id = snippet['channelId']
            channel_request = youtube.channels().list(
                part="snippet",
                id=channel_id
            )
            channel_response = channel_request.execute()
            if channel_response.get('items'):
                metadata['channel_name'] = channel_response['items'][0]['snippet']['title']
        
        return metadata

    except Exception as e:
        print(f"Error fetching video metadata: {e}")
        return {}


if __name__ == "__main__":
    # --- Configuration ---
    # You need a valid YouTube Video ID here.
    # For example, 'dQw4w9WgXcQ' is for Rick Astley - Never Gonna Give You Up
    video_id_to_analyze = "2nXztS_1s7o" 
    comments_limit = 1000  # Adjust based on your YouTube API quota and analysis needs

    print("Starting YouTube Comment Sentiment Analysis...")

    #getting video stats and data from youtube.videos()
    video_data = get_video_metadata(video_id_to_analyze, YOUTUBE_API_KEY)
    print(video_data)

    if not video_data:
        print("Could not fetch video metadata. Aborting.")
    else:
        print(f"Analyzing video: '{video_data.get('title', 'N/A')}' by '{video_data.get('channel_name', 'N/A')}'")

    # --- Step 1: Fetch YouTube Comments ---
    if not YOUTUBE_API_KEY:
        print("Error: YouTube API Key not loaded. Please ensure it's set in your .env file.")
    else:
        raw_comments = get_youtube_comments(video_id_to_analyze, YOUTUBE_API_KEY, comments_limit)
        translated_comments = [GoogleTranslator(source='auto', target='en').translate(c)
        for c in raw_comments]
        print(translated_comments)
        if raw_comments:
            # --- Step 2: Preprocess Text Data ---
            # Create a list of (original_comment, preprocessed_comment) tuples
            processed_comment_tuples = [
                (original, preprocess_text(original)) for original in translated_comments
            ]
            print(f"Finished preprocessing {len(processed_comment_tuples)} comments.")
            print(processed_comment_tuples)
            
            # --- Step 3: Perform Sentiment Analysis ---
            sentiment_results_df = analyze_sentiment(processed_comment_tuples)
            
            # --- Step 4: Analyze and Visualize Results ---
            print(f"\nTotal comments analyzed: {len(sentiment_results_df)}")
            print("\nSentiment Distribution:")
            print(sentiment_results_df['sentiment'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
            
            # Display some basic descriptive statistics of the compound score
            print("\nCompound Sentiment Score Statistics:")
            print(sentiment_results_df['compound'].describe())

            visualize_sentiment(sentiment_results_df)
        else:
            print("No comments were fetched for analysis. Please check the video ID or API key/quota.")

    print("\nSentiment analysis process completed.")