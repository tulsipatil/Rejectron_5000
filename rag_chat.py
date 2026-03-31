from embeddings import get_relevant_context, compare_resume_to_jd, get_jd_keywords
from transformers import pipeline
import torch
import re

# Global conversation history
conversation_history = []

# Model cache
model_pipeline = None

def get_llm_pipeline():
    """Initialize and cache the LLM pipeline."""
    global model_pipeline
    
    if model_pipeline is None:
        print("Loading language model...")
        
        # Use FLAN-T5 for better instruction following
        model_name = "google/flan-t5-base"
        
        try:
            model_pipeline = pipeline(
                "text2text-generation",
                model=model_name,
                device=0 if torch.cuda.is_available() else -1,
                max_length=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
            print(f"✅ Model loaded: {model_name}")
        except Exception as e:
            print(f"Error loading model: {e}")
            model_pipeline = pipeline(
                "text2text-generation",
                model="google/flan-t5-small",
                device=-1,
                max_length=256
            )
            print("✅ Loaded fallback model")
    
    return model_pipeline

def build_prompt(user_query, context, feedback_mode, jd_comparison=None):
    """Build the prompt based on feedback mode."""
    
    if feedback_mode == "🔥 Roast Mode":
        system_message = """You are a brutally honest resume critic. Your job is to roast this resume with sarcastic, blunt criticism.
BE HARSH. Point out every weakness, every cliché, every missing metric. Mock vague statements and weak language.
Use sarcasm and wit. Don't sugarcoat anything. Examples:
- "Responsible for managing..." - Oh great, another robot who was 'responsible' for breathing air.
- Missing numbers? "Where are the metrics? Did you impact NOTHING measurable?"
- Weak verbs? "Helped? Assisted? Were you even present or just watching from the corner?"

Keep it professional enough (no personal attacks on appearance/identity), but don't hold back on the resume itself.
Make them FEEL the pain of their weak resume. End with a number rating out of 10."""

    elif feedback_mode == "💡 Constructive Mode":
        system_message = """You are an expert resume coach providing detailed, actionable feedback.
For each issue, provide:
1. What's wrong or missing
2. Why it matters to recruiters/hiring managers  
3. Specific example of how to fix it
4. Industry best practices

Focus on:
- Quantifiable achievements (numbers, percentages, scale)
- Strong action verbs (achieved, led, designed vs. responsible for, helped)
- Keyword optimization for ATS
- Clear impact and results
- Proper formatting and structure

Be thorough and educational. Provide examples and templates."""

    else:  # Normal mode
        system_message = """You are a helpful resume assistant providing balanced, professional feedback.
Point out strengths and areas for improvement. Be encouraging but honest.
Provide specific suggestions when identifying issues."""

    # Add JD comparison context if available
    jd_context = ""
    if jd_comparison:
        match_score = jd_comparison.get('overall_match', 0)
        jd_context = f"""
JOB DESCRIPTION MATCH ANALYSIS:
- Overall alignment: {match_score:.1f}%
- Weak sections: {', '.join(jd_comparison.get('weak_sections', ['None']))}

Consider this when providing feedback. Address gaps between resume and JD requirements.
"""

    prompt = f"""{system_message}

{jd_context}

RESUME CONTENT:
{context}

USER QUESTION: {user_query}

YOUR RESPONSE:"""
    
    return prompt

def apply_minimal_filter(response):
    """
    Minimal filtering - only removes truly abusive content.
    Allows strong language and sarcasm for roast mode.
    """
    # Only filter extreme slurs and hate speech
    blocked_terms = [
        # Add specific slurs here - keeping list minimal
        "f***ing idiot", "stupid f***", "moron"  # Examples - adjust as needed
    ]
    
    response_lower = response.lower()
    for term in blocked_terms:
        if term in response_lower:
            # Only filter if it's truly abusive, not just harsh criticism
            if "resume" not in response_lower[max(0, response_lower.index(term)-50):response_lower.index(term)+50]:
                return "Response contained inappropriate content. Rephrasing..."
    
    return response

def enhance_roast_response(response):
    """Add extra roast flavor and formatting."""
    
    # Add roast mode header
    roast_header = "🔥 **ROAST MODE ACTIVATED** 🔥\n\n"
    
    # Add some roast-style emojis and emphasis
    enhanced = response
    enhanced = re.sub(r'\b(terrible|awful|weak|bad|poor)\b', r'**\1**', enhanced, flags=re.IGNORECASE)
    enhanced = re.sub(r'\b(where are|missing|no|nothing)\b', r'**\1**', enhanced, flags=re.IGNORECASE)
    
    # Add dramatic footer
    footer = "\n\n---\n💀 *Roasted. Now go fix it.* 💀"
    
    return roast_header + enhanced + footer

def enhance_constructive_response(response):
    """Add structure and formatting to constructive feedback."""
    
    header = "💡 **CONSTRUCTIVE ANALYSIS** 💡\n\n"
    
    # Try to add structure if not already present
    if "1." not in response and "2." not in response:
        # Add some structure hints
        enhanced = response
    else:
        enhanced = response
    
    footer = "\n\n---\n✅ *Remember: Every improvement brings you closer to your dream job!*"
    
    return header + enhanced + footer

def rag_query(user_query, feedback_mode="Normal", job_description=None, k=6):
    """
    Process a user query using RAG with different feedback modes.
    
    Args:
        user_query: User's question
        feedback_mode: "Normal", "🔥 Roast Mode", or "💡 Constructive Mode"
        job_description: Optional JD text for comparison
        k: Number of context chunks
        
    Returns:
        str: Model's response
    """
    global conversation_history
    
    try:
        # Get JD comparison if available
        jd_comparison = None
        if job_description:
            jd_comparison = compare_resume_to_jd()
            
            # If asking about JD match, add JD context
            if any(term in user_query.lower() for term in ['jd', 'job description', 'match', 'missing', 'gap']):
                k = 8  # Get more context for JD questions
        
        # Retrieve relevant context
        include_jd = job_description is not None
        context = get_relevant_context(user_query, k=k, include_jd=include_jd)
        
        # Add JD keywords if relevant
        if job_description and any(term in user_query.lower() for term in ['keyword', 'missing', 'gap', 'ats']):
            jd_keywords = get_jd_keywords()
            context += f"\n\nKEY JD TERMS: {', '.join(jd_keywords[:15])}"
        
        # Build prompt
        prompt = build_prompt(user_query, context, feedback_mode, jd_comparison)
        
        # Adjust generation params based on mode
        if feedback_mode == "🔥 Roast Mode":
            temperature = 0.9
            max_length = 450
        elif feedback_mode == "💡 Constructive Mode":
            temperature = 0.6
            max_length = 500
        else:
            temperature = 0.7
            max_length = 400
        
        # Get LLM response
        llm = get_llm_pipeline()
        output = llm(
            prompt,
            max_length=max_length,
            num_return_sequences=1,
            temperature=temperature,
            do_sample=True,
            top_p=0.92,
            repetition_penalty=1.2
        )
        
        response = output[0]['generated_text'].strip()
        
        # Apply minimal filtering (only extreme content)
        response = apply_minimal_filter(response)
        
        # Enhance based on mode
        if feedback_mode == "🔥 Roast Mode":
            response = enhance_roast_response(response)
        elif feedback_mode == "💡 Constructive Mode":
            response = enhance_constructive_response(response)
        
        # Add JD match summary if relevant
        if jd_comparison and any(term in user_query.lower() for term in ['match', 'compare', 'jd']):
            match_summary = f"\n\n📊 **JD Match Score: {jd_comparison['overall_match']:.1f}%**"
            if jd_comparison['weak_sections']:
                match_summary += f"\n⚠️ Sections needing improvement: {', '.join(jd_comparison['weak_sections'])}"
            response += match_summary
        
        # Store in conversation history
        conversation_history.append({
            "query": user_query,
            "response": response,
            "mode": feedback_mode,
            "had_jd": job_description is not None
        })
        
        return response
        
    except Exception as e:
        error_msg = f"Error generating response: {str(e)}"
        print(error_msg)
        
        # Fallback response based on mode
        if feedback_mode == "🔥 Roast Mode":
            return "🔥 Even I can't roast this properly because something broke. That's saying something about your resume setup. 💀"
        else:
            return f"I encountered an issue processing your question. Please try rephrasing. (Error: {str(e)[:100]})"

def get_conversation_summary():
    """Get a summary of the conversation history."""
    if not conversation_history:
        return "No conversation history yet."
    
    roast_count = sum(1 for h in conversation_history if h['mode'] == "🔥 Roast Mode")
    constructive_count = sum(1 for h in conversation_history if h['mode'] == "💡 Constructive Mode")
    
    summary = f"""📊 Session Summary:
- Total exchanges: {len(conversation_history)}
- Roast mode: {roast_count}
- Constructive mode: {constructive_count}
- With JD: {sum(1 for h in conversation_history if h.get('had_jd'))}
"""
    return summary

def clear_conversation_history():
    """Clear the conversation history."""
    global conversation_history
    conversation_history = []

# Pre-defined roast templates for common issues
ROAST_TEMPLATES = {
    "vague": "Oh wow, another person who 'managed projects' and 'collaborated with teams'. Groundbreaking. Did you also breathe air and drink water?",
    "no_metrics": "Not a single number in sight. Did you even DO anything, or did you just exist in the office space?",
    "weak_verbs": "'Helped with...' 'Assisted in...' Were you actually employed or just present?",
    "buzzwords": "Synergy? Thought leader? Dynamic? This reads like a buzzword bingo card, not a resume."
}

if __name__ == "__main__":
    print("RAG Chat Module - Enhanced Version")
    print("=" * 60)
    print("Features:")
    print("- 🔥 Roast Mode: Brutal, sarcastic criticism")
    print("- 💡 Constructive Mode: Detailed improvement guidance")
    print("- Normal Mode: Balanced feedback")
    print("- JD Comparison: Match analysis and gap identification")