import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser

# 1. .env 파일에서 환경변수(OPENAI_API_KEY) 로드
load_dotenv()

# 2. Output Parser 설정 (결과를 쉼표로 구분된 파이썬 리스트로 변환)
output_parser = CommaSeparatedListOutputParser()
format_instructions = output_parser.get_format_instructions()

# 3. PromptTemplate 작성
prompt = PromptTemplate(
    template="""너는 MBTI 맞춤형 콘텐츠 추천 전문가야.
{mbti} 유형인 사람에게 어울리는 {content_type} 5가지를 추천해줘.

{format_instructions}""",
    input_variables=["mbti", "content_type"],
    partial_variables={"format_instructions": format_instructions}
)

# 4. LLM 모델 설정 (gpt-4o-mini)
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# 5. LCEL 방식 체인 연결 (PromptTemplate -> LLM -> OutputParser)
chain = prompt | llm | output_parser

# 6. 대화형 인터페이스 (while True 루프)
def main():
    print("=" * 50)
    print("🤖 MBTI 맞춤 콘텐츠 추천 서비스 (LangChain)")
    print("종료를 원하시면 '종료'를 입력하세요.")
    print("=" * 50)

    while True:
        print("\n" + "-" * 30)
        mbti_input = input("MBTI 유형을 입력하세요 (예: INFP, ESTJ / 종료): ").strip()
        
        if mbti_input == "종료":
            print("\n프로그램을 종료합니다. 이용해 주셔서 감사합니다!")
            break

        content_input = input("콘텐츠 유형을 입력하세요 (예: 영화, 책, 음악 / 종료): ").strip()
        
        if content_input == "종료":
            print("\n프로그램을 종료합니다. 이용해 주셔서 감사합니다!")
            break

        if not mbti_input or not content_input:
            print("⚠️ MBTI와 콘텐츠 유형을 모두 입력해주세요.")
            continue

        print(f"\n⏳ {mbti_input} 유형을 위한 {content_input} 추천 목록을 생성 중입니다...")

        try:
            # 체인 실행
            recommendations = chain.invoke({
                "mbti": mbti_input,
                "content_type": content_input
            })

            # 결과 출력 (리스트 형식 확인)
            print(f"\n🎯 [{mbti_input}] 유형에게 추천하는 {content_input} 목록:")
            for idx, item in enumerate(recommendations, 1):
                print(f"  {idx}. {item.strip()}")
            
            print(f"\n파이썬 데이터 타입: {type(recommendations)}") # list 형태 확인용

        except Exception as e:
            print(f"❌ 오류가 발생했습니다: {e}")

if __name__ == "__main__":
    main()