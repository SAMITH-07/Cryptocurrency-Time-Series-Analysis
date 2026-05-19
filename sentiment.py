import urllib.request
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd

def get_crypto_news(crypto_name, max_articles=10):
    """
    Fetch recent news headlines related to the cryptocurrency using Google News RSS.
    """
    try:
        # Encode the search query
        query = urllib.parse.quote(f"{crypto_name} cryptocurrency")
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        response = urllib.request.urlopen(req)
        xml_page = response.read()
        
        soup = BeautifulSoup(xml_page, 'xml')
        items = soup.find_all('item', limit=max_articles)
        
        news_list = []
        for item in items:
            title = item.title.text
            pub_date = item.pubDate.text
            link = item.link.text
            news_list.append({
                'title': title,
                'pub_date': pub_date,
                'link': link
            })
            
        return news_list
    except Exception as e:
        print(f"Error fetching news: {e}")
        return []

def analyze_sentiment(news_list):
    """
    Analyze the sentiment of a list of news headlines using VADER.
    """
    if not news_list:
        return pd.DataFrame(), 0.0, "Neutral"
        
    analyzer = SentimentIntensityAnalyzer()
    
    for item in news_list:
        score = analyzer.polarity_scores(item['title'])
        item['compound'] = score['compound']
        item['pos'] = score['pos']
        item['neg'] = score['neg']
        item['neu'] = score['neu']
        
    df = pd.DataFrame(news_list)
    
    # Calculate average sentiment
    avg_compound = df['compound'].mean()
    
    if avg_compound >= 0.05:
        overall_sentiment = "Bullish (Positive)"
    elif avg_compound <= -0.05:
        overall_sentiment = "Bearish (Negative)"
    else:
        overall_sentiment = "Neutral"
        
    return df, avg_compound, overall_sentiment
