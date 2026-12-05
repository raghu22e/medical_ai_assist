"""Response shaping for YouTube video cards."""


def video_card(title, video_id, url, thumbnail, channel="", description="") -> dict:
    return {
        "title": title,
        "video_id": video_id,
        "url": url,
        "thumbnail": thumbnail,
        "channel": channel,
        "description": description,
    }
