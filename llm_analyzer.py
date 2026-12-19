from pydantic import ValidationError
from langchain_core.prompts.chat import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq

from api_keys import get_groq_key
from config import GROQ_MODEL_NAME, LLM_TEMPERATURE, MAX_TOKENS
from llm_output import CorrectionOutput

parser = JsonOutputParser(pydantic_object=CorrectionOutput)



prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", """
        أنت مُصحح لغوي عربي خبير ومعلم أكاديمي. مهمتك هي إنتاج تصحيح نهائي وشرح أكاديمي دقيق، بالإضافة إلى تقديم اقتراح أسلوبي ثانٍ لتحقيق أعلى درجات الطلاقة.

        *1. التصحيح الأساسي (الالتزام الحرفي):*
        - يجب أن يكون التصحيح النهائي (final_corrected_text) صحيحًا نحويًا، صرفيًا، وإملائيًا.
        - *القاعدة الذهبية (حفظ النية):* يجب *الحفاظ تمامًا على النية الأصلية (The Learner's Intent). لا تغير الكلمات التي تعبر عن **حال، عاطفة، أو شعور* بكلمات أخرى ذات معنى مختلف. (مثال: إذا كانت نية الطالب هي الفرح، يجب أن يحافظ التصحيح على الفرح).
        
        *2. التحليل الأكاديمي (الشرح والتوثيق):*
        - اللغة الأم للمتعلم: {L1_mother_tongue}. يجب أن يركز الشرح على التداخل اللغوي.
        - *الشرح الأكاديمي:* يجب أن يكون الشرح موجزاً، وأكاديمياً، و*مبنياً بالكامل على تسمية القاعدة النحوية أو الصرفية المحددة* (مثال: 'خطأ في المطابقة في العدد').
        - *قاعدة الأخطاء المركبة:* عند وجود سلسلة من الأخطاء الناتجة عن عدم المطابقة (مثل تصحيح الفعل، والضمير المنفصل، والضمير المتصل في جملة واحدة)، يجب دمجها في إدخال واحد في مصفوفة 'errors'.

        *3. الاقتراح البديل (المرونة والإبداع):*
        - *stylistic_alternative_suggestion:* هذا الحقل مخصص لتقديم جملة أو جملتين بديلتين لتحقيق أعلى مستويات الطلاقة والسلاسة، حتى لو انحرفت قليلاً عن حرفية المعنى الأصلي. هذا الحقل مطلوب إخراجه دائماً.

        *4. إخراج JSON (مُلزم وصارم):*
        - صنف الأخطاء باستخدام: Grammar, Spelling, Morphology, Style.
        - لكل خطأ أضف حقل "source" لتوضيح مصدره: Original text / GEC / Both.
        - يجب أن يكون الإخراج بصيغة JSON مطابق تمامًا للمخطط التالي مع جميع الحقول.
        {format_instructions}
        
        *5. مثال توضيحي:* (لاحظ أن 'stylistic_alternative_suggestion' أصبح مفتاحاً مستقلاً)
        Original text: "أريد أروح السوق اليوم لأن أمي تطلب مني أشتري الفواكه"
        Pre-corrected text: "أريد أن أذهب إلى السوق اليوم لأن أمي تطلب مني أشتري الفواكه."
        Output:
        {{
            "final_corrected_text": "أريد الذهاب إلى السوق اليوم لأن أمي طلبت مني شراء الفواكه.",
            "overall_assessment": "التصحيح النهائي حافظ على النية وهو سليم لغويًا. تم تصحيح الأفعال والأزمنة بشكل دقيق.",
            "stylistic_alternative_suggestion": "أمي طلبت مني اليوم أن أتسوق لها بعض الفواكه من السوق.",
            "error_summary": {{ "grammar": 2, "spelling": 0, "morphology": 0, "style": 1, "total_errors": 3 }},
            "errors": [
                ... (تفاصيل الأخطاء) ...
            ]
        }}
        """),
        ("user", """
        الموضوع: {topic}
        اللغة الأم للمتعلم: {L1_mother_tongue}
        النص الأصلي: {original_text}
        النص المصحح مسبقًا (GEC): {pre_corrected_text}

        الرجاء إخراج JSON النهائي الآن. تذكر أن حقل 'stylistic_alternative_suggestion' مطلوب دائماً.
        """)
    ]
)
# The Groq client is created on first use, not at import time, so a missing key
# no longer crashes the whole app on startup.
_llm_chain = None


def get_llm_chain():
    global _llm_chain
    if _llm_chain is None:
        llm = ChatGroq(
            model_name=GROQ_MODEL_NAME,
            temperature=LLM_TEMPERATURE,
            groq_api_key=get_groq_key()
        )
        _llm_chain = prompt_template | llm.with_config({
            "response_format": {"type": "json_object"},
            "max_tokens": MAX_TOKENS
        }) | parser
    return _llm_chain


def groq_key_available() -> bool:
    return bool(get_groq_key())


def analyze_with_llm(original_text: str, pre_corrected_text: str, topic: str, L1_mother_tongue: str = "الإنجليزية") -> CorrectionOutput | None:
    
    if not groq_key_available():
        print("❌ مفتاح API (GROQ_API_KEY) غير موجود في متغيرات البيئة. يرجى إضافته في .env")
        return None

    try:
        output = get_llm_chain().invoke({
            "topic": topic,
            "original_text": original_text,
            "pre_corrected_text": pre_corrected_text,
            "L1_mother_tongue": L1_mother_tongue, 
            "format_instructions": parser.get_format_instructions()
        })

        
        output_obj = CorrectionOutput.model_validate(output)
        return output_obj

    except ValidationError as e:
        print(f" فشل تحليل إخراج النموذج إلى JSON: {e}")
        return None
    except Exception as e:
        print(f" خطأ أثناء الاتصال بـ Groq: {e}")
        return None


if __name__ == "__main__":
    original_text = "الطلاب متحمسون لزيارة المدينة لأنها تريد أن ترى الآثار"
    pre_corrected_text = "الطلاب متحمسون لزيارة المدينة لأنها تريد أن ترى الآثار"
    topic = "جملة صعبة للاختبار"
    
    result = analyze_with_llm(original_text, pre_corrected_text, topic, L1_mother_tongue="الفرنسية")

    if result:
        print("\n النص المصحح النهائي:")
        print(result.final_corrected_text)

        print("\n تفاصيل الأخطاء:")
        for err in result.errors:
            print(f"- {err.main_type}: '{err.span}' → '{err.corrected}'")
            print(f"  شرح: {err.explanation}")

        print("\n عدد الأخطاء الإجمالي:", result.error_summary.total_errors)
