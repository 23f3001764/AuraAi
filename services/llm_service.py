# services/llm_service.py
# ─────────────────────────────────────────────────────────────────────────────
# UPDATED: Replaced Google Gemini with Ollama (same pattern as ollama_agent.py)
#
# Keys read from .env:
#   OLLAMA_API_KEY  — Bearer token for Ollama Cloud (ollama.com/settings/keys)
#   OLLAMA_MODEL    — model name, default: gemma4:31b-cloud
#   OLLAMA_HOST     — set this to use local Ollama, e.g. http://localhost:11434
#                     if not set, falls back to Ollama Cloud API
# ─────────────────────────────────────────────────────────────────────────────

import os
import logging
import requests
from typing import Dict, List
from dotenv import load_dotenv

load_dotenv()  # make sure .env is loaded even if main.py hasn't done it yet

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA CONFIG  (mirrors ollama_agent.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

OLLAMA_CLOUD_URL  = "https://ollama.com/api/chat"
OLLAMA_LOCAL_HOST = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/")

def _api_url() -> str:
    """Return local URL if OLLAMA_HOST is set, otherwise use Ollama Cloud."""
    if OLLAMA_LOCAL_HOST:
        return f"{OLLAMA_LOCAL_HOST}/api/chat"
    return OLLAMA_CLOUD_URL


def _call_ollama(system_prompt: str, user_prompt: str, timeout: int = 120) -> str:
    """
    Shared Ollama caller — identical pattern to ollama_agent.py _call_ollama().
    Returns raw string content from the model.
    Raises RuntimeError on HTTP/network failures.
    """
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    model   = os.environ.get("OLLAMA_MODEL", "gemma4:31b-cloud")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = {
        "model":   model,
        "stream":  False,
        # No "format": "json" here — headlines are plain text, not JSON
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "options": {
            "temperature": 0.9,   # creative for headline generation
            "top_p":       0.95,
            "top_k":       40,
            "num_predict": 80,    # headlines are short — no need for more
        },
    }

    url = _api_url()
    logger.info("Ollama call: url=%s model=%s", url, model)

    try:
        resp = requests.post(url, json=body, headers=headers, timeout=timeout)
    except requests.Timeout:
        raise RuntimeError(f"Ollama API timed out after {timeout}s")
    except requests.ConnectionError as e:
        raise RuntimeError(f"Ollama API connection failed: {e}")

    if resp.status_code == 401:
        raise RuntimeError(
            "Ollama API 401 Unauthorized. "
            "Check OLLAMA_API_KEY at https://ollama.com/settings/keys"
        )
    if resp.status_code == 404:
        model_name = body["model"]
        if not OLLAMA_LOCAL_HOST:
            raise RuntimeError(
                f"Ollama Cloud: model '{model_name}' not found. "
                "Use gemma4:31b-cloud for the cloud API."
            )
        raise RuntimeError(
            f"Ollama local model '{model_name}' not found. "
            f"Run: ollama pull {model_name}"
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:400]}")

    return resp.json().get("message", {}).get("content", "")


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

HEADLINE_SYSTEM = (
    "You are a Gen-Z social media expert creating VIRAL city headlines. "
    "Reply with ONE short headline only — no explanation, no quotes, no formatting. "
    "Max 10 words. Include 1-2 emojis."
)

FUTURE_MOOD_SYSTEM = (
    "You are a Gen-Z oracle predicting city vibes. "
    "Reply with ONE short future-tense prediction only — no explanation, no quotes, no formatting. "
    "Max 12 words. Include 1-2 emojis. Use Gen-Z slang."
)


# ─────────────────────────────────────────────────────────────────────────────
# LLMService
# ─────────────────────────────────────────────────────────────────────────────

class LLMService:
    """
    LLM service using Ollama (cloud or local).

    The constructor signature intentionally still accepts gemini_api_key so
    main.py does not need to change its call site — the parameter is simply
    ignored. All config comes from environment variables.
    """

    def __init__(self, gemini_api_key: str = ""):
        # gemini_api_key is kept for backward-compat with main.py — not used
        api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
        model   = os.environ.get("OLLAMA_MODEL", "gemma4:31b-cloud")

        if api_key:
            logger.info("LLMService: using Ollama (model=%s, endpoint=%s)", model, _api_url())
        else:
            logger.warning(
                "LLMService: OLLAMA_API_KEY not set — LLM calls will fail. "
                "Set OLLAMA_API_KEY in .env (get key at https://ollama.com/settings/keys)"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC: generate Gen-Z headline
    # ─────────────────────────────────────────────────────────────────────────

    async def generate_genz_headline_from_raw_data(
        self,
        city: str,
        news_items: List[Dict],
        tweet_items: List[Dict],
        weather: Dict,
        trending_topics: List[str],
    ) -> str:
        """
        Generate a viral Gen-Z headline from actual raw news + tweets + weather.
        Raises Exception on failure (no silent fallbacks — same contract as before).
        """
        if not news_items and not tweet_items:
            raise Exception(f"No news or tweet content available for {city}")

        # Build the user prompt (identical structure to original Gemini version)
        news_content    = self._format_actual_news_content(news_items)
        tweet_content   = self._format_actual_tweet_content(tweet_items)
        weather_content = self._format_weather_content(weather)

        user_prompt = f"""
You are a Gen-Z social media expert creating VIRAL headlines about {city} based on REAL-TIME DATA.

ANALYZE THIS ACTUAL DATA FROM {city}:

CURRENT WEATHER:
{weather_content}

ACTUAL NEWS HEADLINES ({len(news_items)} articles):
{news_content}

ACTUAL SOCIAL MEDIA POSTS ({len(tweet_items)} posts):
{tweet_content}

TRENDING TOPICS:
{', '.join(trending_topics) if trending_topics else 'No specific trends detected'}

TASK: Create ONE viral Gen-Z headline that captures the REAL VIBE of {city} right now.

REQUIREMENTS:
✅ Analyze the ACTUAL news headlines and social media content
✅ Use authentic Gen-Z slang (no cap, periodt, slay, vibes, fr, rn, lowkey, highkey, bussin, sus, etc.)
✅ Reference what's ACTUALLY happening from the real data
✅ Keep under 10 words maximum
✅ Include 1-2 emojis that match the actual mood from content
✅ Sound like a viral TikTok/Instagram story caption
✅ Combine the real weather + actual news themes + social sentiment
✅ Be specific about what's trending based on actual content

EXAMPLES OF STYLE:
"Mumbai startup funding + monsoon vibes got everyone hyped rn 🌧️✨"
"Delhi air quality protests but resilience stays strong fr 💪"
"Bangalore tech news + perfect weather = main character energy 💻☀️"

Based on the ACTUAL content analysis above, generate ONE perfect viral Gen-Z headline ONLY (no extra text):
        """

        try:
            raw = _call_ollama(HEADLINE_SYSTEM, user_prompt, timeout=120)
            headline = self._clean_headline(raw)
            if not headline or len(headline) < 5:
                raise Exception(f"Ollama returned invalid headline: '{raw[:80]}'")
            logger.info("Generated Gen-Z headline for %s: %s", city, headline)
            return headline
        except Exception as e:
            logger.error("Ollama headline generation failed for %s: %s", city, e)
            raise Exception(f"Failed to generate headline for {city}: {str(e)}")

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC: generate future mood forecast
    # ─────────────────────────────────────────────────────────────────────────

    async def generate_future_mood_from_raw_data(
        self,
        city: str,
        news_items: List[Dict],
        tweet_items: List[Dict],
        weather: Dict,
        trending_topics: List[str],
    ) -> str:
        """
        Predict the future mood (Gen-Z style) from actual raw data.
        Raises Exception on failure.
        """
        if not news_items and not tweet_items:
            raise Exception(f"No news or tweet content available for {city}")

        news_content    = self._format_actual_news_content(news_items)
        tweet_content   = self._format_actual_tweet_content(tweet_items)
        weather_content = self._format_weather_content(weather)

        user_prompt = f"""
You are a Gen-Z oracle predicting future moods about {city} based on REAL-TIME DATA.

ANALYZE THIS ACTUAL DATA FROM {city}:

CURRENT WEATHER:
{weather_content}

ACTUAL NEWS HEADLINES ({len(news_items)} articles):
{news_content}

ACTUAL SOCIAL MEDIA POSTS ({len(tweet_items)} posts):
{tweet_content}

TRENDING TOPICS:
{', '.join(trending_topics) if trending_topics else 'No specific trends detected'}

TASK: Predict the future mood for {city} based on the ACTUAL CONTENT above.

REQUIREMENTS:
✅ Analyze the ACTUAL news headlines and social media content
✅ Use authentic Gen-Z slang (no cap, periodt, slay, vibes, fr, rn, lowkey, highkey, bussin, sus, etc.)
✅ Keep under 12 words maximum
✅ Include 1-2 emojis that match the actual mood
✅ Sound like a viral TikTok/Instagram story caption
✅ Make it sound FUTURE TENSE — what to expect if you visit tomorrow
✅ Be creative and imaginative

EXAMPLES OF STYLE:
"Shower not working, no worries, pack and come to Mumbai 🌧️✨"
"Worried about GST on cigarettes? Don't worry, Delhi got you covered 👀💪"
"Born in Bangalore, reached home after B.Tech — traffic moves faster than life 🚗"

Based on the ACTUAL content, generate ONE perfect Gen-Z style future mood ONLY (no extra text):
        """

        try:
            raw = _call_ollama(FUTURE_MOOD_SYSTEM, user_prompt, timeout=120)
            headline = self._clean_headline(raw)
            if not headline or len(headline) < 5:
                raise Exception(f"Ollama returned invalid mood: '{raw[:80]}'")
            logger.info("Generated Future Mood for %s: %s", city, headline)
            return headline
        except Exception as e:
            logger.error("Ollama mood generation failed for %s: %s", city, e)
            raise Exception(f"Failed to generate mood for {city}: {str(e)}")

    # ─────────────────────────────────────────────────────────────────────────
    # LEGACY COMPAT
    # ─────────────────────────────────────────────────────────────────────────

    async def generate_catchy_headline(
        self,
        city: str,
        weather: Dict,
        mood_metrics: Dict,
        trending_topics: List[str],
        news_count: int,
        tweet_count: int,
    ) -> str:
        """Legacy method — calls generate_genz_headline_from_raw_data with stub data."""
        fake_news   = [{"title": f"{city} general news update",       "description": "", "sentiment_compound": 0}]
        fake_tweets = [{"text":  f"General {city} social media buzz", "sentiment_compound": 0}]
        return await self.generate_genz_headline_from_raw_data(
            city=city,
            news_items=fake_news,
            tweet_items=fake_tweets,
            weather=weather,
            trending_topics=trending_topics,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE FORMATTERS  (unchanged from original llm_service.py)
    # ─────────────────────────────────────────────────────────────────────────

    def _format_actual_news_content(self, news_items: List[Dict]) -> str:
        """Format ACTUAL news headlines and descriptions for LLM analysis."""
        if not news_items:
            return "No news content available"

        formatted = []
        for i, item in enumerate(news_items, 1):
            title       = item.get("title", "").strip()
            description = item.get("description", "").strip()
            source      = item.get("source_name", "")
            sentiment   = item.get("sentiment_compound", 0)

            if title:
                text = f"{i}. HEADLINE: {title}"
                if description and len(description) < 200:
                    text += f"\n   DESCRIPTION: {description}"
                text += f"\n   SOURCE: {source} | SENTIMENT: {sentiment:.2f}"
                formatted.append(text)

        return "\n\n".join(formatted) if formatted else "No meaningful news content"

    def _format_actual_tweet_content(self, tweet_items: List[Dict]) -> str:
        """Format ACTUAL tweet texts for LLM analysis."""
        if not tweet_items:
            return "No social media content available"

        formatted = []
        for i, item in enumerate(tweet_items, 1):
            text      = item.get("text", "").strip()
            sentiment = item.get("sentiment_compound", 0)
            likes     = item.get("like_count", 0)
            retweets  = item.get("retweet_count", 0)

            if text:
                t = f"{i}. TWEET: {text}"
                t += f"\n   ENGAGEMENT: {likes} likes, {retweets} retweets | SENTIMENT: {sentiment:.2f}"
                formatted.append(t)

        return "\n\n".join(formatted) if formatted else "No meaningful social media content"

    def _format_weather_content(self, weather: Dict) -> str:
        """Format weather data for LLM context."""
        if not weather:
            return "No weather data available"

        temp       = weather.get("temperature_c", "Unknown")
        condition  = weather.get("condition", "Unknown")
        humidity   = weather.get("humidity", "Unknown")
        feels_like = weather.get("feels_like_c", "Unknown")
        wind       = weather.get("wind_kph", "Unknown")

        return (
            f"Temperature: {temp}°C | Condition: {condition} | "
            f"Feels like: {feels_like}°C | Humidity: {humidity}% | Wind: {wind} kph"
        )

    def _clean_headline(self, headline: str) -> str:
        """Strip quotes, markdown, prefixes and trailing lines from a headline."""
        if not headline:
            return ""

        headline = headline.replace('"', "").replace("'", "").strip()
        headline = headline.replace("**", "").replace("*", "")

        # Remove prefixes like "Headline:" or "1."
        headline = headline.split(":", 1)[-1].strip()
        headline = headline.lstrip("1234567890. ").strip()

        # Keep only the first line
        if "\n" in headline:
            headline = headline.split("\n")[0].strip()

        # Ensure starts with uppercase
        if headline and not headline[0].isupper():
            headline = headline.capitalize()

        return headline
