from pydantic import BaseModel, Field
from typing import List

class ErrorSummary(BaseModel):
    grammar: int = Field(..., description="عدد الأخطاء النحوية")
    spelling: int = Field(..., description="عدد الأخطاء الإملائية")
    morphology: int = Field(..., description="عدد أخطاء الصرف/تشكيل")
    style: int = Field(..., description="عدد أخطاء الأسلوب/ترقيم")
    total_errors: int = Field(..., description="إجمالي الأخطاء")

class ErrorDetail(BaseModel):
    span: str = Field(..., description="النص الخطأ")
    corrected: str = Field(..., description="التصحيح النهائي للنص")
    explanation: str = Field(..., description="شرح مبسط للخطأ")
    main_type: str = Field(..., description="تصنيف الخطأ (Grammar, Spelling, Morphology, Style)")

class CorrectionOutput(BaseModel):
    final_corrected_text: str = Field(..., description="النص النهائي المصحح بالكامل")
    error_summary: ErrorSummary = Field(..., description="ملخص الأخطاء حسب التصنيف")
    errors: List[ErrorDetail] = Field(..., description="قائمة تفصيلية لكل خطأ")
