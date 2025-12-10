import re
import statistics
from datetime import datetime
import streamlit as st
from openai import OpenAI
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib

# 폰트 설정
font_path = "C:/Windows/Fonts/malgun.ttf"
try:
    font_name = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams["font.family"] = font_name
    matplotlib.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


# GPT-3.5-turbo로 감정분석
client = OpenAI()

def analyze_sentiment_gpt(text: str) -> str:
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "너는 연애 감정 분석 전문가다. "
                        "사용자가 준 문장을 읽고, 전체적인 감정을 "
                        "'긍정', '부정', '중립' 중 하나로만 대답해."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "다음 문장의 감정을 '긍정', '부정', '중립' 중 "
                        "정확히 하나의 단어로만 답해줘.\n"
                        f"문장: {text}"
                    )
                }
            ],
            temperature=0.1,
        )
        result = response.choices[0].message.content.strip()

        if "긍정" in result:
            return "긍정"
        elif "부정" in result:
            return "부정"
        elif "중립" in result:
            return "중립"
        else:
            return "중립"
    except Exception as e:
        st.error(f"감정 분석 중 오류 발생: {e}")
        return "중립"


# 여러 문장 한 번에 처리
def analyze_sentiment_batch_gpt(texts):

    if not texts:
        return []

    # 텍스트 전처리
    joined = ""
    for i, t in enumerate(texts, start=1):
        # 쉼표, 줄바꿈 제거
        safe_t = t.replace("\n", " ").replace(",", " ")
        joined += f"{i}. {safe_t}\n"

    prompt = (
        "다음은 연인 사이의 카카오톡 대화 메세지 목록이야.\n"
        "각 문장의 전반적인 감정을 '긍정', '부정', '중립' 중 하나로만 분류해줘.\n"
        "반드시 아래 형식으로만, 한 줄에 하나씩 답해.\n"
        "형식: 번호,감정\n"
        "예시:\n"
        "1,긍정\n"
        "2,부정\n"
        "3,중립\n"
        "------\n"
        f"{joined}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "너는 연애 감정 분석 전문가다. "
                        "사용자가 준 여러 문장의 감정을 정확히 구분해야 한다."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
        )
        result_text = response.choices[0].message.content.strip()

        # 결과 텍스트 -> 리스트 변환
        lines = [l.strip() for l in result_text.splitlines() if l.strip()]
        sentiments = ["중립"] * len(texts)

        for line in lines:
            parts = line.split(",")
            if len(parts) != 2:
                continue
            try:
                idx = int(parts[0]) - 1
            except ValueError:
                continue
            if 0 <= idx < len(texts):
                emo = parts[1].strip()
                if "긍정" in emo:
                    sentiments[idx] = "긍정"
                elif "부정" in emo:
                    sentiments[idx] = "부정"
                elif "중립" in emo:
                    sentiments[idx] = "중립"

        return sentiments

    except Exception as e:
        st.error(f"배치 감정 분석 중 오류 발생: {e}")
        return ["중립"] * len(texts)


# 메세지 클래스 정의
class Message:
    def __init__(self, timestamp, speaker, content):
        self.timestamp = timestamp
        self.speaker = speaker
        self.content = content
        self.response_time_sec = None
        self.is_question = False


# 카톡 txt 파싱
def analyze_talk_stream(lines):
    messages = []
    # 카톡 대화 패턴 (이름 / 시간 / 내용)
    CHAT_PATTERN = re.compile(
        r"^(\d{4})\. ?(\d{1,2})\. ?(\d{1,2})\. (오전|오후) (\d{1,2}:\d{1,2}), (.*?) : (.*)$"
    )

    last_msg = None

    for raw_line in lines:
        line = raw_line.rstrip("\n")

        # 날짜 구분선 찾기
        if re.match(r"^\d{4}년 \d{1,2}월 \d{1,2}일", line.strip()):
            last_msg = None
            continue

        # 메시지 패턴 찾기
        chat_match = CHAT_PATTERN.match(line)
        if chat_match:
            year = int(chat_match.group(1))
            month = int(chat_match.group(2))
            day = int(chat_match.group(3))
            ampm = chat_match.group(4)
            clock = chat_match.group(5)
            speaker = chat_match.group(6)
            content = chat_match.group(7)

            # 시:분 분리
            hour_str, minute_str = clock.split(":")
            hour = int(hour_str)
            minute = int(minute_str)

            # 오전/오후 → 24시간제로 변환
            if ampm == "오전":
                if hour == 12:
                    hour = 0
            else:  # 오후
                if hour != 12:
                    hour += 12

            timestamp = datetime(year, month, day, hour, minute)

            msg = Message(timestamp, speaker, content)
            messages.append(msg)
            last_msg = msg
        else:
            # 여러 줄의 메시지를 앞줄에 이어붙이기
            if last_msg is not None and line.strip() != "":
                last_msg.content += "\n" + line

    return messages


# 응답 시간 계산
def calculate_response_times(messages):
    for i in range(1, len(messages)):
        # 화자가 바뀔 때만 응답 시간 계산
        if messages[i].speaker != messages[i - 1].speaker:
            time_diff = messages[i].timestamp - messages[i - 1].timestamp
            messages[i].response_time_sec = time_diff.total_seconds()
    return messages


# 응답 안정성 계산
def calculate_stability(messages):
    speaker_times = {}

    for msg in messages:
        if msg.response_time_sec is not None:
            speaker_times.setdefault(msg.speaker, []).append(msg.response_time_sec)

    stability_report = {}

    for speaker, times in speaker_times.items():
        if len(times) < 2:
            continue
        avg_time = statistics.mean(times)
        std_dev = statistics.stdev(times)

        stability_report[speaker] = {
            "average": avg_time,
            "stdev": std_dev,
            "count": len(times),
        }

    return stability_report


# 질문의 수 계산
def analyze_curiosity(messages):
    # 의문사 및 의문형 어미 리스트
    question_keywords = [
        "누구",
        "뭐해",
        "머해",
        "언제",
        "어디",
        "무엇",
        "뭐",
        "왜",
        "어떻게",
        "얼마",
        "몇",
        "누가",
    ]
    question_endings = ["니", "을까", "ㄹ까", "는지", "은지", "야?", "해?", "지?", "?"]

    speaker_stats = {}

    for msg in messages:
        if msg.speaker not in speaker_stats:
            speaker_stats[msg.speaker] = {"total_count": 0, "question_count": 0}

        speaker_stats[msg.speaker]["total_count"] += 1

        is_question = False
        content = msg.content.strip()

        # 물음표 확인
        if "?" in content:
            is_question = True
        else:
            # 의문사가 있는지 확인
            if any(word in content for word in question_keywords):
                is_question = True
            # 의문형 어미로 끝나는지 확인
            elif any(content.endswith(ending) for ending in question_endings):
                is_question = True

        msg.is_question = is_question

        if is_question:
            speaker_stats[msg.speaker]["question_count"] += 1

    curiosity_report = {}
    for speaker, stats in speaker_stats.items():
        if stats["total_count"] > 0:
            ratio = stats["question_count"] / stats["total_count"]
            curiosity_report[speaker] = {
                "ratio": ratio,
                "question_count": stats["question_count"],
            }
    return curiosity_report


# 감정 분석 (화자별 따뜻함 / 갈등 점수)
def analyze_emotional_score(messages):
    # 화자별 점수 딕셔너리 
    emotion_by_speaker = {}

    total = len(messages)
    if total == 0:
        return emotion_by_speaker

    # 전체 진행상황 표시
    progress = st.progress(0, text=f"감정 분석 중... (0 / {total})")

    batch_size = 50  # 한 번에 보낼 메세지 수

    processed = 0
    while processed < total:
        batch_msgs = messages[processed : processed + batch_size]
        batch_texts = [m.content for m in batch_msgs]

        # 여러 개를 한 번에 GPT에 보내서 감정 결과 리스트로 받기
        sentiments = analyze_sentiment_batch_gpt(batch_texts)

        # 화자별 결과 집계
        for msg, emo in zip(batch_msgs, sentiments):
            speaker = msg.speaker
            if speaker not in emotion_by_speaker:
                emotion_by_speaker[speaker] = {"positive": 0, "negative": 0}

            if emo == "긍정":
                emotion_by_speaker[speaker]["positive"] += 1
            elif emo == "부정":
                emotion_by_speaker[speaker]["negative"] += 1

        processed += len(batch_msgs)

        progress.progress(
            processed / total, text=f"감정 분석 중... ({processed} / {total})"
        )

    progress.empty()

    return emotion_by_speaker


# Streamlit UI
def main():
    st.title("카톡 연애 대화 심리 분석기 HeartDecord")
    st.write("카카오톡 txt 파일을 업로드하면 서로의 심리를 분석합니다.")

    uploaded_file = st.file_uploader("카카오톡 txt 파일을 업로드하세요", type=["txt"])

    if uploaded_file is not None:
        # 인코딩 처리
        raw_bytes = uploaded_file.read()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("cp949")

        lines = text.splitlines()

        # 1단계 분석 (텍스트 파일 분석)
        parsed_messages = analyze_talk_stream(lines)
        final_messages = calculate_response_times(parsed_messages)

        if not final_messages:
            st.error("메시지를 읽을 수 없습니다. 파일 형식을 확인해주세요.")
            return

        st.success(f"총 {len(final_messages)}개의 메시지 파싱됨.")

        # 2단계 분석 (안정성)
        stability_result = calculate_stability(final_messages)

        # 3단계 분석 (호기심)
        curiosity_result = analyze_curiosity(final_messages)

        # 4단계 분석 (감정 점수)
        emotion_by_speaker = analyze_emotional_score(final_messages)

        # UI 분할
        col1, col2 = st.columns(2)

        # 왼쪽 : 응답 안정성
        with col1:
            st.subheader("응답 안정성 분석 결과")

            if not stability_result:
                st.warning("응답 패턴을 분석할 데이터가 충분하지 않습니다.")
            else:
                for speaker, stats in stability_result.items():
                    st.markdown(f"화자: **{speaker}**")
                    st.markdown(f"- 응답 횟수: **{stats['count']}회**")
                    st.markdown(
                        f"- 평균 응답 시간: **{stats['average']:.1f}초 "
                        f"(약 {stats['average']/60:.1f}분)**"
                    )
                    st.markdown(f"- 불규칙성 (표준편차): **{stats['stdev']:.1f}**")

                    if stats["stdev"] > 3600:
                        st.warning("응답 텀이 들쭉날쭉합니다. 주의가 필요합니다.")
                    else:
                        st.info("응답 속도가 비교적 안정적입니다.")

        # 오른쪽 : 호기심 지수
        with col2:
            st.subheader("호기심 지수 분석 결과")

            if not curiosity_result:
                st.warning("데이터 부족")
            else:
                for speaker, stats in curiosity_result.items():
                    ratio_percent = stats["ratio"] * 100
                    st.markdown(f"화자: **{speaker}**")
                    st.markdown(f"- 총 질문 횟수: **{stats['question_count']}회**")
                    st.markdown(f"- 질문 비율: **{ratio_percent:.1f}%**")

                    if ratio_percent > 15.0:
                        st.success("질문의 수가 많습니다. 호기심 높음")
                    elif ratio_percent < 5.0:
                        st.warning("질문의 수가 적습니다. 호기심 낮음")
                    else:
                        st.info("적절한 수준의 호기심을 보입니다.")

        # 감정 분석 결과 (따뜻함 / 갈등위험)
        st.markdown("---")
        st.subheader("감정 분석 결과 (화자별 따뜻함 / 갈등)")

        if not emotion_by_speaker:
            st.warning("감정 분석 결과가 없습니다.")
        else:
            for speaker, scores in emotion_by_speaker.items():
                pos = scores["positive"]
                neg = scores["negative"]
                st.markdown(f"### 화자: **{speaker}**")
                st.markdown(f"- 따뜻함(긍정) 점수 : **{pos}**")
                st.markdown(f"- 갈등 위험(부정) 점수 : **{neg}**")

                if pos > neg:
                    st.success("부정적인 표현보다 **긍정적인 표현이 더 많습니다.**")
                elif neg > pos:
                    st.warning("긍정적인 표현보다 **부정적인 표현이 더 많습니다.**")
                else:
                    st.info("긍정적 표현과 부정적 표현의 빈도가 **비슷합니다.**")

        # 아래 : 핵심 지표 막대 그래프
        st.markdown("---")
        st.subheader("핵심 지표 비교 (화자별 따뜻함 / 갈등 / 호기심)")

        if emotion_by_speaker:
            speakers = list(emotion_by_speaker.keys())
            n = len(speakers)

            fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(8, 3 * n))

            if n == 1:
                axes = [axes]

            for ax, speaker in zip(axes, speakers):
                scores = emotion_by_speaker[speaker]
                warm = scores["positive"]
                conflict = scores["negative"]
                curiosity_percent = 0.0
                if speaker in curiosity_result:
                    curiosity_percent = curiosity_result[speaker]["ratio"] * 100

                labels = ["따뜻함(긍정)", "갈등 위험(부정)", "호기심(질문 비율%)"]
                values = [warm, conflict, curiosity_percent]

                ax.barh(
                    labels,
                    values,
                    color=["#4dabf7", "#ffa8a8", "#ffd43b"],
                    height=0.4,
                )
                ax.set_title(f"{speaker} 핵심 지표")
                ax.set_xlabel("값")

            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("그래프로 표시할 감정 데이터가 없습니다.")


# 앱 실행
if __name__ == "__main__":
    main()
