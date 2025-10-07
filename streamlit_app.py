import os
import streamlit as st
import requests
import json

st.set_page_config(page_title="CocktailIQ", page_icon="🍸", layout="wide")

# Top banner bar for clear branding
st.markdown(
    """
    <div style="background: linear-gradient(90deg,#6C2BD9,#3B82F6); padding: 10px 16px; border-radius: 6px; margin-bottom: 12px;">
      <div style="display:flex; align-items:center; gap:10px; color:#fff; font-weight:600;">
        <span>🍸</span>
        <span>CocktailIQ</span>
        <span style="opacity:.85; font-weight:500;">— Molecular Mixology</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Allow overriding API base via env; default to FastAPI port 8017
API_BASE = os.environ.get("COCKTAILIQ_API", "http://127.0.0.1:8017")

st.title("🍸 CocktailIQ - AI Mixologist")
st.markdown("*Powered by molecular flavor analysis and machine learning*")

tab1, tab2, tab3, tab4 = st.tabs(["🔄 Substitute Ingredient", "🔍 Find Similar Cocktails", "⚗️ Technique Effects", "📏 Balance Meter"])

# Tab 1: Ingredient Substitution
with tab1:
    st.header("Ingredient Substitution")
    st.markdown("Find the best substitutes for any cocktail ingredient based on flavor chemistry and category matching.")

    col1, col2 = st.columns([2, 1])

    with col1:
        ingredient = st.text_input("What ingredient are you missing?", placeholder="e.g., lime juice, vodka, simple syrup")

    with col2:
        top_k = st.slider("Number of results", 3, 10, 5)

    if st.button("Find Substitutes", type="primary"):
        if ingredient:
            with st.spinner("Analyzing flavor compounds..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/substitute",
                        json={"ingredient": ingredient, "top_k": top_k}
                    )

                    if response.status_code == 200:
                        data = response.json()
                        results = data["results"]

                        st.success(f"Found {len(results)} substitutes for **{ingredient}**")

                        for i, item in enumerate(results, 1):
                            score = item.get("final", item.get("score", 0.0))
                            name = item["ingredient"]
                            score_pct = min(int(score * 100), 100)

                            with st.expander(f"{i}. {name.title()}  —  {score:.3f}"):
                                st.progress(score_pct / 100)
                                colA, colB, colC = st.columns(3)
                                with colA:
                                    claude_norm = item.get('claude_norm', 0.0)
                                    cosine_score = item.get('cosine', 0.0)
                                    st.metric("Claude norm", f"{claude_norm:.3f}")
                                    st.metric("Cosine", f"{cosine_score:.3f}")
                                with colB:
                                    chem_overlap = item.get('chem_overlap', 0.0)
                                    category_match = item.get('category_match', 0.0)
                                    st.metric("Chem overlap", f"{chem_overlap:.3f}")
                                    st.metric("Category match", f"{category_match:.0f}")
                                with colC:
                                    mmr_delta = item.get('mmr_delta', 0.0)
                                    st.metric("MMR delta", f"{mmr_delta:.0f}")
                                
                                # Show explanation
                                if claude_norm > 0.5:
                                    st.success("✅ High Claude score - AI recommends this substitute")
                                elif cosine_score > 0.3:
                                    st.info("🔬 Good flavor similarity")
                                elif chem_overlap > 0.2:
                                    st.info("⚗️ Shared chemical compounds")
                                else:
                                    st.warning("⚠️ Low similarity - use with caution")
                                
                                st.caption("Score components are normalized/blended; higher is better.")
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Failed to connect to API: {e}")
        else:
            st.warning("Please enter an ingredient")

# Tab 2: Similar Cocktails
with tab2:
    st.header("Find Similar Cocktails")
    st.markdown("Discover cocktails similar to one you know, or create a custom mix and find matches.")

    mode = st.radio("Search mode:", ["By cocktail name", "By ingredients"], horizontal=True)

    if mode == "By cocktail name":
        cocktail_name = st.text_input("Enter cocktail name:", placeholder="e.g., Margarita, Old Fashioned")
        top_k_similar = st.slider("Number of results:", 3, 10, 5, key="similar_k")

        if st.button("Find Similar", type="primary", key="find_similar_name"):
            if cocktail_name:
                with st.spinner("Computing cocktail vectors..."):
                    try:
                        response = requests.post(
                            f"{API_BASE}/similar",
                            json={"name": cocktail_name, "top_k": top_k_similar}
                        )

                        if response.status_code == 200:
                            data = response.json()
                            results = data["results"]

                            st.success(f"Found {len(results)} cocktails similar to **{cocktail_name}**")

                            for i, item in enumerate(results, 1):
                                score = item["score"]
                                name = item["cocktail"]

                                score_pct = min(int(score * 100), 100)
                                st.markdown(f"**{i}. {name}**")
                                st.progress(score_pct / 100)
                                st.caption(f"Similarity score: {score:.3f}")
                                st.divider()
                        else:
                            st.error(f"Error: {response.text}")
                    except Exception as e:
                        st.error(f"Failed to connect to API: {e}")
            else:
                st.warning("Please enter a cocktail name")

    else:  # By ingredients
        st.info("Custom ingredient mixing coming soon! This will let you enter your own ingredients and find matching cocktails.")

# Tab 3: Technique Effects
with tab3:
    st.header("Cocktail Technique Effects")
    st.markdown("Understand how different techniques affect your cocktail's flavor profile.")

    st.markdown("""
    ### How Techniques Transform Flavor

    Different cocktail techniques don't just mix ingredients - they transform them through dilution, temperature, and aeration.

    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### 🧊 Shaking
        - **Dilution**: 20-25%
        - **ABV Change**: -20%
        - **Effect**: High dilution, cold, aerated
        - **Best for**: Citrus-based cocktails, drinks with juice/cream
        - **Examples**: Margarita, Daiquiri, Whiskey Sour
        """)

        st.markdown("""
        #### 🥄 Stirring
        - **Dilution**: 12-18%
        - **ABV Change**: -15%
        - **Effect**: Moderate dilution, silky texture
        - **Best for**: Spirit-forward cocktails
        - **Examples**: Martini, Manhattan, Negroni
        """)

    with col2:
        st.markdown("""
        #### 🥤 Building
        - **Dilution**: 5-15%
        - **ABV Change**: -10%
        - **Effect**: Minimal dilution, carbonation preserved
        - **Best for**: Highballs, fizzy drinks
        - **Examples**: Gin & Tonic, Mojito, Moscow Mule
        """)

        st.markdown("""
        #### 🌀 Blending
        - **Dilution**: 25-35%
        - **ABV Change**: -30%
        - **Effect**: Very high dilution, frothy, cold
        - **Best for**: Frozen cocktails, tropical drinks
        - **Examples**: Frozen Margarita, Piña Colada, Frozen Daiquiri
        """)

    st.divider()
    st.info("💡 **Coming soon**: Interactive balance meter to analyze if your cocktail is balanced and how to fix it!")

# Tab 4: Balance Meter
with tab4:
    st.header("Balance Meter")
    st.markdown("Estimate balance and harmony of a recipe.")

    technique = st.selectbox("Technique", ["shake", "stir", "build", "blend"], index=0)
    st.caption("Enter ingredients (name and ml). Add rows as needed.")
    num_rows = st.number_input("Ingredients", min_value=1, max_value=10, value=3, step=1)

    entries = []
    for i in range(int(num_rows)):
        c1, c2 = st.columns([3, 1])
        with c1:
            ing = st.text_input(f"Ingredient {i+1}", key=f"bal_ing_{i}")
        with c2:
            ml = st.number_input(f"ml", key=f"bal_ml_{i}", min_value=0.0, value=0.0, step=5.0)
        if ing and ml > 0:
            entries.append({"ingredient": ing, "ml": ml})

    if st.button("Analyze Balance", type="primary", key="analyze_balance"):
        if not entries:
            st.warning("Add at least one ingredient with ml > 0")
        else:
            with st.spinner("Computing balance & harmony..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/harmony",
                        json={"ingredients": entries, "technique": technique},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        data = resp.json()

                        if "error" in data:
                            st.error(data["error"])
                        else:
                            # Overall score
                            overall = data.get("overall_score", 0.0)
                            rating = data.get("rating", "Unknown")

                            st.subheader(f"Overall: {rating}")
                            st.progress(overall)
                            st.caption(f"Score: {overall:.2f} / 1.00")

                            # Component scores
                            st.divider()
                            st.markdown("### Component Scores")

                            scores = data.get("scores", {})
                            col1, col2, col3, col4 = st.columns(4)

                            with col1:
                                st.metric("Diversity", f"{scores.get('diversity', 0):.2f}")
                            with col2:
                                st.metric("Proportions", f"{scores.get('proportions', 0):.2f}")
                            with col3:
                                st.metric("Chemistry", f"{scores.get('chemistry', 0):.2f}")
                            with col4:
                                st.metric("Harmony", f"{scores.get('harmony', 0):.2f}")

                            # Recommendations
                            st.divider()
                            st.markdown("### Recommendations")

                            recommendations = data.get("recommendations", [])
                            for i, rec in enumerate(recommendations, 1):
                                if "No major adjustments" in rec:
                                    st.success(f"✓ {rec}")
                                else:
                                    st.info(f"{i}. {rec}")
                    else:
                        st.error(f"Error: {resp.text}")
                except Exception as e:
                    st.error(f"Failed to connect to API: {e}")

# Sidebar
st.sidebar.title("About CocktailIQ")
st.sidebar.markdown("""
This AI mixologist uses:
- **Molecular flavor analysis** (FlavorDB chemistry compounds)
- **Machine learning** (MRR@10: 0.80)
- **Category-aware substitution** (191 ingredients across 53 categories)
- **Physics-based technique modeling**

**Current Performance:**
- Substitution accuracy: 80%
- 426 curated cocktails
- 100% chemistry coverage
""")

st.sidebar.divider()
st.sidebar.markdown("Built with ❤️ using FastAPI + Streamlit")

# Footer identifier
st.markdown(
    """
    <div style="opacity:.7; font-size:12px; margin-top:20px; text-align:center;">
      CocktailIQ UI (port 8510) • API: 127.0.0.1:8017 • Ensemble v3 (Filtered)
    </div>
    """,
    unsafe_allow_html=True,
)
