import base64
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="PARS Revenue Intelligence | LF Consulting",
    page_icon="📊",
    layout="wide"
)

def carregar_img_base64(caminho_arquivo):
    caminho = Path(__file__).parent / caminho_arquivo
    if caminho.exists():
        return base64.b64encode(caminho.read_bytes()).decode()
    return None

logo_lf_b64 = carregar_img_base64("lf_logo.png")
logo_pars_b64 = carregar_img_base64("pars_logo.png")

st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 8px; border-left: 4px solid #004a99; box-shadow: 0 2px 4px rgba(0,0,0,0.05);}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    .stToolbarActions {visibility: hidden;}
    .header-logos {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #ffffff;
        padding: 14px 24px;
        border-radius: 10px;
        border-bottom: 3px solid #004a99;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        margin-bottom: 18px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# CONTROLE DE ACESSO CENTRALIZADO
# ---------------------------------------------------------
if "autenticado" not in st.session_state:
    st.session_state["autenticado"] = False

if not st.session_state["autenticado"]:
    col_esq, col_centro, col_dir = st.columns([1, 1.2, 1])
    with col_centro:
        st.markdown("<br>", unsafe_allow_html=True)
        if logo_lf_b64:
            logo_dir_html = f'<span style="color:#cbd5e1; font-size:22px;">|</span><img src="data:image/png;base64,{logo_pars_b64}" style="height:34px;">' if logo_pars_b64 else ""
            st.markdown(f"""
                <div style="display:flex; justify-content:center; gap:20px; align-items:center; margin-bottom:20px; padding:12px; background:#fff; border-radius:8px;">
                    <img src="data:image/png;base64,{logo_lf_b64}" style="height:42px;">
                    {logo_dir_html}
                </div>
            """, unsafe_allow_html=True)
        st.markdown("### 🔐 Acesso Restrito | Painel Executivo PARS")
        st.caption("Insira o código de acesso exclusivo enviado pela LF Consulting para visualizar a demonstração.")
        
        with st.form("form_login_pars"):
            senha = st.text_input("Código de acesso:", type="password", placeholder="Digite a chave aqui...")
            submit = st.form_submit_button("Acessar Painel", type="primary", use_container_width=True)
            
            if submit:
                senha_correta = str(st.secrets.get("SENHA_DEMO", "pars2026")).strip()
                if senha.strip() == senha_correta:
                    st.session_state["autenticado"] = True
                    st.rerun()
                else:
                    st.error("Código incorreto. Verifique a chave enviada.")
    st.stop()


# ---------------------------------------------------------
# CABEÇALHO CORPORATIVO (LF CONSULTING x PARS)
# ---------------------------------------------------------
if logo_lf_b64:
    logo_cliente_html = f'<img src="data:image/png;base64,{logo_pars_b64}" style="height:36px;">' if logo_pars_b64 else '<span style="color:#004a99; font-weight:700; font-size:18px;">PARS</span>'
    st.markdown(f"""
        <div class="header-logos">
            <div style="display:flex; align-items:center; gap:14px;">
                <img src="data:image/png;base64,{logo_lf_b64}" style="height:44px;">
                <span style="color:#64748b; font-size:13px; border-left:1px solid #cbd5e1; padding-left:12px;">
                    Data Science Customized Console
                </span>
            </div>
            <div>
                {logo_cliente_html}
            </div>
        </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 1. BASE SINTÉTICA COM CONTAS ANONIMIZADAS REALISTAS
# ---------------------------------------------------------
@st.cache_data
def gerar_dados_revops(n_registros=600):
    np.random.seed(42)
    
    prefixos = [
        "Grupo", "Companhia", "Empresas", "Corporação", "Holding",
        "Indústrias", "Construtora", "Construtora", "Banco", "Rede",
        "Laboratórios", "Logística", "Energia", "Telecom", "Varejo"
    ]
    nucleos = [
        "Júpiter", "Saturno", "Órion", "Andrômeda", "Vega", "Altair",
        "Sirius", "Antares", "Centauro", "Fênix", "Atlas", "Titã",
        "Netuno", "Mercúrio", "Apolo", "Polaris", "Horizonte", "Vértice",
        "Ômega", "Delta", "Nexus", "Helios", "Cassiopeia", "Pégaso"
    ]
    sufixos = ["S/A", "Ltda", "Brasil", "Global", "Tech", "Participações"]
    
    nomes_contas = []
    for i in range(n_registros):
        p = prefixos[i % len(prefixos)]
        n = nucleos[(i * 7) % len(nucleos)]
        s = sufixos[(i * 3) % len(sufixos)]
        nomes_contas.append(f"{p} {n} {s} ({100+i})")

    fabricantes = ['Adobe', 'Autodesk', 'HubSpot', 'Esri', 'Red Hat', 'Workato / RPA']
    canais = ['Canal Enterprise SP', 'Parceiro Sul Tech', 'Canal Gov Brasília/RJ', 'Integrador AEC MG', 'Revenda Digital NE']
    segmentos = ['Mídia & Criação', 'Engenharia & Construção', 'Setor Público', 'Indústria', 'Serviços & Varejo']
    
    df = pd.DataFrame({
        'Conta_Cliente': nomes_contas,
        'Fabricante_Principal': np.random.choice(fabricantes, n_registros, p=[0.38, 0.27, 0.14, 0.08, 0.08, 0.05]),
        'Canal_Parceiro': np.random.choice(canais, n_registros),
        'Segmento': np.random.choice(segmentos, n_registros),
        'ARR_BRL': np.round(np.random.lognormal(mean=10.6, sigma=0.75, size=n_registros), 2),
        'Licencas_Ativas': np.random.randint(10, 300, n_registros),
        'Adocao_Console_Pct': np.round(np.random.uniform(30, 100, n_registros), 1),
        'Usa_IA_Fabricante': np.random.choice([0, 1], n_registros, p=[0.65, 0.35]),
        'Qtd_Fabricantes_PARS': np.random.choice([1, 2, 3], n_registros, p=[0.68, 0.24, 0.08]),
        'Dias_Para_Renovacao': np.random.randint(5, 180, n_registros),
        'Ciclo_Cotacao_Fechamento_Dias': np.round(np.random.gamma(shape=2.2, scale=5.0, size=n_registros), 1),
        'Gargalo_Aprovacao_VIP_h': np.round(np.random.gamma(shape=2.0, scale=7.5, size=n_registros), 1),
        'Atrito_Cadastro_Canal': np.random.choice([0, 1], n_registros, p=[0.76, 0.24])
    })
    
    prob_churn = (
        0.50 * (1 - df['Adocao_Console_Pct'] / 100) +
        0.15 * (1 - df['Usa_IA_Fabricante']) +
        0.20 * df['Atrito_Cadastro_Canal'] +
        np.random.normal(0, 0.07, n_registros)
    )
    df['Churn_Real'] = (prob_churn > 0.36).astype(int)
    
    df['Score_Cross_Sell'] = np.clip(
        np.round((df['Adocao_Console_Pct'] * 0.65) + ((3 - df['Qtd_Fabricantes_PARS']) * 15) + np.random.normal(0, 5, n_registros), 1),
        10, 99
    )
    return df

df = gerar_dados_revops()

# ---------------------------------------------------------
# 2. MODELO PREDITIVO DE RISCO DE RENOVAÇÃO
# ---------------------------------------------------------
@st.cache_resource
def treinar_modelo(data):
    features = [
        'ARR_BRL', 'Licencas_Ativas', 'Adocao_Console_Pct',
        'Usa_IA_Fabricante', 'Ciclo_Cotacao_Fechamento_Dias',
        'Gargalo_Aprovacao_VIP_h', 'Atrito_Cadastro_Canal'
    ]
    X = data[features]
    y = data['Churn_Real']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    
    data['Risco_Churn_Pct'] = np.round(clf.predict_proba(X)[:, 1] * 100, 1)
    imp = pd.DataFrame({'Fator': features, 'Peso': clf.feature_importances_}).sort_values('Peso', ascending=True)
    return data, imp

df, importancias = treinar_modelo(df)

def classificar_nba(row):
    if row['Risco_Churn_Pct'] >= 65:
        if row['Usa_IA_Fabricante'] == 0:
            return "🚨 Risco: Workshop IA & Adoção", "Agendar workshop de adoção de IA (Firefly/AI) + revisão de licenças ociosas."
        return "🚨 Risco: Destravar Operação VIP", "Destravar pendência operacional com canal e antecipar negociação VIP."
    elif row['Score_Cross_Sell'] >= 78 and row['Qtd_Fabricantes_PARS'] == 1:
        if row['Fabricante_Principal'] == 'Adobe':
            return "💎 Expansão: Ofertar HubSpot / Workato", "Ofertar HubSpot (CRM/Marketing) ou Workato (integração) para base criativa."
        return "💎 Expansão: Ofertar Adobe / RPA", "Ofertar Adobe Acrobat Sign / Creative Cloud ou Automação RPA."
    return "✅ Manutenção: Cadência Padrão", "Manter cadência padrão de relacionamento com o canal."

resultados_nba = df.apply(classificar_nba, axis=1)
df['Categoria_NBA'] = [r[0] for r in resultados_nba]
df['Next_Best_Action'] = [r[1] for r in resultados_nba]

# ---------------------------------------------------------
# 3. SIDEBAR COM FILTROS DROPDOWN (VISÃO LIMPA)
# ---------------------------------------------------------
st.sidebar.title("Painel de Diretoria | PARS")
st.sidebar.caption("Visão Consolidada de Unidades & Canais")

bu_opcoes = ["Todos"] + sorted(df['Fabricante_Principal'].unique().tolist())
bu_selecionada = st.sidebar.selectbox("Unidade de Negócio (Fabricante):", options=bu_opcoes, index=0)

canal_opcoes = ["Todos"] + sorted(df['Canal_Parceiro'].unique().tolist())
canal_selecionado = st.sidebar.selectbox("Canal / Parceiro:", options=canal_opcoes, index=0)

nba_opcoes = ["Todos"] + sorted(df['Categoria_NBA'].unique().tolist())
nba_selecionada = st.sidebar.selectbox("Filtro Next Best Action:", options=nba_opcoes, index=0)

df_filt = df.copy()
if bu_selecionada != "Todos":
    df_filt = df_filt[df_filt['Fabricante_Principal'] == bu_selecionada]
if canal_selecionado != "Todos":
    df_filt = df_filt[df_filt['Canal_Parceiro'] == canal_selecionado]
if nba_selecionada != "Todos":
    df_filt = df_filt[df_filt['Categoria_NBA'] == nba_selecionada]

# ---------------------------------------------------------
# 4. KPIS DE NEGÓCIO
# ---------------------------------------------------------
st.title("📊 Inteligência Comercial, Expansão de Base & Eficiência de Canais")
st.markdown("**Objetivo:** Dar previsibilidade às renovações, identificar oportunidades de Cross-Sell entre BUs e acelerar o ciclo de fechamento dos canais.")

c1, c2, c3, c4 = st.columns(4)
arr_total = df_filt['ARR_BRL'].sum()
arr_risco = df_filt[df_filt['Risco_Churn_Pct'] >= 65]['ARR_BRL'].sum()
pipeline_cross = df_filt[(df_filt['Score_Cross_Sell'] >= 78) & (df_filt['Qtd_Fabricantes_PARS'] == 1)]['ARR_BRL'].sum() * 0.25
ciclo_medio = df_filt['Ciclo_Cotacao_Fechamento_Dias'].mean() if len(df_filt) > 0 else 0

pct_risco = (arr_risco / arr_total * 100) if arr_total > 0 else 0

c1.metric("ARR Sob Gestão", f"R$ {arr_total/1e6:.2f} M")
c2.metric("ARR em Risco de Renovação", f"R$ {arr_risco/1e6:.2f} M", delta=f"{pct_risco:.1f}% da carteira", delta_color="inverse")
c3.metric("Potencial Cross-Sell (Novo ARR)", f"+ R$ {pipeline_cross/1e6:.2f} M", delta="Contas mono-fabricante engajadas")
c4.metric("Ciclo Médio Cotação -> Fechamento", f"{ciclo_medio:.1f} dias", delta="Meta: 8.0 dias", delta_color="inverse")

st.divider()

# ---------------------------------------------------------
# 5. ABAS EXECUTIVAS (COM REDE DE CONEXÕES NA ABA 4)
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 1. Proteção de ARR & Cross-Sell (Data Science)",
    "⚡ 2. Velocidade Comercial & Canais (Processos)",
    "💰 3. Simulador de Impacto na Meta (ROI)",
    "🕸️ 4. Rede de Conexões & Ecossistema (Graph Analytics)"
])

# --- ABA 1 ---
with tab1:
    col_a, col_b = st.columns([1.4, 1])
    with col_a:
        fig_matriz = px.scatter(
            df_filt,
            x='Adocao_Console_Pct',
            y='Score_Cross_Sell',
            size='ARR_BRL',
            color='Fabricante_Principal',
            hover_data=['Conta_Cliente', 'Canal_Parceiro', 'Risco_Churn_Pct'],
            title="Matriz Estratégica: Adoção no Console vs. Propensão a Cross-Sell",
            labels={'Adocao_Console_Pct': '% Adoção no Console', 'Score_Cross_Sell': 'Score de Expansão (Cross-Sell)'}
        )
        fig_matriz.add_vline(x=60, line_dash="dash", line_color="red", annotation_text="Alerta Churn (<60%)")
        fig_matriz.add_hline(y=78, line_dash="dash", line_color="green", annotation_text="Zona de Expansão")
        st.plotly_chart(fig_matriz, use_container_width=True)
        
    with col_b:
        fig_imp = px.bar(
            importancias, x='Peso', y='Fator', orientation='h',
            title="Drivers que mais impactam a Retenção",
            color_discrete_sequence=['#004a99']
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.info("💡 **Alavanca Comercial:** Contas que ativam recursos de IA do fabricante (ex: Adobe Firefly) têm retenção significativamente maior e maior abertura para adquirir soluções complementares da PARS.")

    st.subheader("🤖 Fila Prioritária com Next Best Action (Contas Anonimizadas)")
    prioridade = df_filt.sort_values('ARR_BRL', ascending=False)
    st.dataframe(
        prioridade[['Conta_Cliente', 'Fabricante_Principal', 'Canal_Parceiro', 'ARR_BRL', 'Dias_Para_Renovacao', 'Risco_Churn_Pct', 'Score_Cross_Sell', 'Categoria_NBA', 'Next_Best_Action']].head(15),
        use_container_width=True
    )

# --- ABA 2 ---
with tab2:
    st.subheader("Onde o Processo Comercial Perde Velocidade?")
    p1, p2 = st.columns(2)
    with p1:
        canal_perf = df_filt.groupby('Canal_Parceiro').agg(
            Ciclo_Dias=('Ciclo_Cotacao_Fechamento_Dias', 'mean'),
            Atrito_Pct=('Atrito_Cadastro_Canal', lambda x: x.mean()*100),
            ARR_Total=('ARR_BRL', 'sum')
        ).reset_index()
        fig_c = px.bar(
            canal_perf.sort_values('Ciclo_Dias', ascending=False),
            x='Canal_Parceiro', y='Ciclo_Dias', color='Atrito_Pct',
            title="Tempo Médio de Fechamento por Canal (Cor = % Atrito Operacional)",
            labels={'Ciclo_Dias': 'Dias para Fechar', 'Atrito_Pct': '% Retrabalho'}
        )
        st.plotly_chart(fig_c, use_container_width=True)
        
    with p2:
        bu_perf = df_filt.groupby('Fabricante_Principal')['Gargalo_Aprovacao_VIP_h'].mean().reset_index()
        fig_bu = px.bar(
            bu_perf.sort_values('Gargalo_Aprovacao_VIP_h', ascending=False),
            x='Fabricante_Principal', y='Gargalo_Aprovacao_VIP_h',
            title="Tempo Médio de Provisionamento / Aprovação por Fabricante (Horas)",
            color_discrete_sequence=['#d9534f']
        )
        st.plotly_chart(fig_bu, use_container_width=True)
        
    st.warning("⚙️ **Visão de Facilitação de Processos:** Facilitar o fluxo entre Executivo Comercial, Canal e Mesa de Operações reduz o ciclo de venda e libera o time comercial de tarefas burocráticas de correção de pedido.")

# --- ABA 3 (COM DONUT CHART) ---
with tab3:
    st.subheader("Simulador de Ganho de Receita para a Diretoria de Negócios")
    s1, s2 = st.columns(2)
    rec_churn = s1.slider("% de ARR em risco recuperado com atuação antecipada", 5, 40, 15)
    conv_cross = s2.slider("% de conversão do pipeline de Cross-Sell entre BUs", 5, 35, 12)
    
    ganho_retencao = arr_risco * (rec_churn / 100)
    ganho_expansao = (df_filt[(df_filt['Score_Cross_Sell'] >= 78) & (df_filt['Qtd_Fabricantes_PARS'] == 1)]['ARR_BRL'].sum() * 0.30) * (conv_cross / 100)
    impacto_total = ganho_retencao + ganho_expansao
    
    col_sim_metrics, col_sim_chart = st.columns([1.1, 1])
    
    with col_sim_metrics:
        st.metric("ARR Protegido (Churn Evitado)", f"R$ {ganho_retencao:,.2f}")
        st.metric("Novo ARR Gerado (Cross-Sell)", f"R$ {ganho_expansao:,.2f}")
        st.metric("Impacto Total Direto na Meta", f"R$ {impacto_total:,.2f}")
        
    with col_sim_chart:
        df_donut = pd.DataFrame({
            'Origem_Receita': ['ARR Base Mantida', 'ARR Protegido (Anti-Churn)', 'Novo ARR (Cross-Sell)'],
            'Valor': [max(arr_total - arr_risco, 0), ganho_retencao, ganho_expansao]
        })
        fig_donut = px.pie(
            df_donut,
            values='Valor',
            names='Origem_Receita',
            hole=0.55,
            title="Composição da Receita Projetada com a Consultoria",
            color='Origem_Receita',
            color_discrete_map={
                'ARR Base Mantida': '#cbd5e1',
                'ARR Protegido (Anti-Churn)': '#0284c7',
                'Novo ARR (Cross-Sell)': '#10b981'
            }
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)

# --- ABA 4 (REDE DE CONEXÕES / GRAPH ANALYTICS) ---
with tab4:
    st.subheader("🕸️ Análise de Rede (Graph Analytics): Ecossistema Canais × Fabricantes × Top Contas")
    st.markdown("Mapeamento topológico das conexões entre **Parceiros de Canal**, **Unidades de Negócio** e as **Top 25 Contas Enterprise** para identificar concentração de risco e pontes de Cross-Sell.")

    top_contas = df_filt.sort_values('ARR_BRL', ascending=False).head(25)
    
    G = nx.Graph()
    for _, row in top_contas.iterrows():
        canal = row['Canal_Parceiro']
        fab = row['Fabricante_Principal']
        conta = row['Conta_Cliente']
        arr = row['ARR_BRL']
        
        G.add_node(canal, tipo='Canal', size=28, color='#f59e0b')
        G.add_node(fab, tipo='Fabricante', size=34, color='#004a99')
        G.add_node(conta, tipo='Cliente', size=16, color='#10b981' if row['Score_Cross_Sell'] >= 78 else '#64748b')
        
        G.add_edge(canal, conta, weight=arr)
        G.add_edge(conta, fab, weight=arr)

    if len(G.nodes) > 0:
        pos = nx.spring_layout(G, k=0.65, seed=42)
        
        edge_x, edge_y = [], []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#cbd5e1'),
            hoverinfo='none',
            mode='lines'
        )

        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
        for node, attr in G.nodes(data=True):
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            grau = G.degree[node]
            node_text.append(f"<b>{node}</b><br>Tipo: {attr['tipo']}<br>Conexões ativas: {grau}")
            node_color.append(attr['color'])
            node_size.append(attr['size'])

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=[n if G.nodes[n]['tipo'] != 'Cliente' else '' for n in G.nodes()],
            textposition="top center",
            hovertext=node_text,
            hoverinfo='text',
            marker=dict(
                color=node_color,
                size=node_size,
                line=dict(width=2, color='white')
            )
        )

        fig_net = go.Figure(data=[edge_trace, node_trace],
                            layout=go.Layout(
                                title="Topologia de Receita: Fabricantes (Azul) • Canais (Laranja) • Contas Expansão (Verde) • Contas Base (Cinza)",
                                showlegend=False,
                                hovermode='closest',
                                margin=dict(b=20, l=5, r=5, t=40),
                                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                height=560
                            ))
        st.plotly_chart(fig_net, use_container_width=True)
        st.info("🧠 **Aplicação Prática de Graph Data Science:** Nós verdes conectados a apenas um nó azul (ex: só Adobe) e intermediados por um canal de alta performance representam os alvos mais fáceis para introduzir um segundo fabricante da PARS usando o relacionamento já existente do parceiro.")
    else:
        st.warning("Selecione ao menos um filtro na barra lateral para visualizar a rede de conexões.")
        

#%%

