<template>
  <div class="knowledge-view kbw-shell" :class="{ 'is-detail': activeKb }">
    <template v-if="!activeKb">
      <div class="kbw-catalog-scroll">
        <header class="kbw-page-header">
          <div>
            <h1>知识库</h1>
            <p>管理文档和知识图谱，测试检索效果。</p>
          </div>
          <BaseButton variant="primary" class="kbw-primary-button" @click="showCreate = true">
            <Plus :size="15" /> 新建知识库
          </BaseButton>
        </header>

        <BaseOverview class="kbw-overview-grid" aria-label="知识库概览" :loading="loading && !kbList.length" :items="[
          { icon: Database, label: '可用知识库', value: kbList.length },
          { icon: CalendarDays, label: '近 30 天新建', value: recentlyCreatedCount },
          { icon: FileStack, label: '支持格式', value: ACCEPT_EXTS.length, fixed: true },
        ]" />

        <section class="kbw-catalog-section">
          <div class="kbw-section-heading">
            <div>
              <h2>全部知识库</h2>
              <p>{{ filteredKbs.length }} 个结果</p>
            </div>
            <div class="kbw-catalog-tools">
              <BaseSearch v-model="catalogQuery" label="搜索知识库" placeholder="搜索名称或描述" />
              <div class="kbw-view-switch" role="group" aria-label="显示方式">
                <button title="卡片视图" aria-label="卡片视图" :aria-pressed="!listView" @click="listView = false"><LayoutGrid :size="16" /></button>
                <button title="列表视图" aria-label="列表视图" :aria-pressed="listView" @click="listView = true"><List :size="17" /></button>
              </div>
            </div>
          </div>

          <BaseState v-if="loading && !kbList.length" loading
            title="正在加载知识库" description="正在读取当前账号可访问的目录。" />
          <BaseState v-else-if="catalogError" error
            title="知识库加载失败" :description="catalogError">
            <BaseButton class="kbw-secondary-button" @click="loadKbs">重新加载</BaseButton>
          </BaseState>
          <BaseState v-else-if="kbList.length === 0" :icon="Database"
            title="还没有知识库" description="新建一个知识库，然后上传可供 Agent 检索的资料。">
            <BaseButton variant="primary" class="kbw-primary-button" @click="showCreate = true">
              <Plus :size="14" /> 新建知识库
            </BaseButton>
          </BaseState>
          <BaseState v-else-if="filteredKbs.length === 0" :icon="SearchX"
            title="没有匹配结果" description="换一个关键词，或清空当前搜索条件。">
            <BaseButton class="kbw-secondary-button" @click="catalogQuery = ''">清空搜索</BaseButton>
          </BaseState>
          <div v-else class="kbw-library-grid" :class="{ 'as-list': listView }">
            <button
              v-for="kb in filteredKbs"
              :key="kb.id"
              class="kbw-library-card"
              @click="selectKb(kb)"
            >
              <svg v-if="!listView" class="kbw-cover" :data-color="coverIndex.get(kb.id) % 4" viewBox="0 0 320 96" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
                <g v-if="coverIndex.get(kb.id) % 3 === 0" fill="none" stroke="currentColor" stroke-width="8">
                  <circle v-for="r in 14" :key="r" cx="120" cy="148" :r="r * 16" />
                </g>
                <g v-else-if="coverIndex.get(kb.id) % 3 === 1" fill="currentColor" transform="rotate(-24 160 48)">
                  <rect v-for="i in 12" :key="i" :x="i * 34 - 76" :y="(i % 3) * 19 - 32" width="24" height="200" rx="12" />
                </g>
                <g v-else fill="currentColor">
                  <path v-for="i in 18" :key="i" d="M210 64 184-180h52Z" :transform="'rotate(' + i * 20 + ' 210 64)'" />
                </g>
              </svg>
              <span class="kbw-library-icon"><Database :size="17" /></span>
              <span class="kbw-library-card-main">
                <span class="kbw-library-title-row">
                  <strong>{{ kb.name }}</strong>
                  <ChevronRight :size="16" />
                </span>
                <span class="kbw-library-description">
                  {{ kb.description || '尚未填写知识库描述。' }}
                </span>
                <span class="kbw-library-meta">
                  <span><Layers3 :size="12" /> {{ shortCollectionName(kb.collection_name) }}</span>
                  <span><CalendarDays :size="12" /> {{ formatDate(kb.created_at) }}</span>
                </span>
              </span>
            </button>
          </div>
        </section>
      </div>
    </template>

    <template v-else>
      <header class="kb-header">
        <div class="kb-path">
          <button title="返回知识库列表" aria-label="返回知识库列表" @click="leaveKb"><ArrowLeft class="kb-back" :size="16" /><span>知识库</span></button>
          <ChevronRight :size="15" />
          <h1 :title="activeKb.description || activeKb.name">{{ activeKb.name }}</h1>
        </div>
        <BaseTabs class="kbw-tabs" aria-label="知识库功能" :items="tabItems" :active="currentTabGroup" @select="selectTab" />
        <div class="kb-actions">
          <button title="在当前知识库提问" aria-label="在当前知识库提问" @click="askKnowledge()"><Sparkles :size="14" /><span>提问</span></button>
          <button title="复制 ID" aria-label="复制 ID" @click="copyKbId"><Copy :size="14" /><span>复制 ID</span></button>
          <button class="kb-fill" title="配置知识库" aria-label="配置知识库" @click="openEditKb"><Pencil :size="14" /><span>配置</span></button>
        </div>
      </header>
      <nav v-if="currentTabGroup === 'evaluation'" class="kb-evaluation-nav" aria-label="评估功能">
        <button :aria-pressed="activeTab === 'evaluation'" @click="selectTab('evaluation')">RAG 评估</button>
        <button :aria-pressed="activeTab === 'benchmarks'" @click="selectTab('benchmarks')">评估基准</button>
      </nav>

      <main ref="detailScroll" class="kbw-detail-scroll" :class="{ 'kb-files-page': activeTab === 'files' }">
        <KnowledgeFiles v-show="activeTab === 'files'" :key="activeKb.id"
          :files="fileList" :loading="filesLoading" :reindexing="reindexingIds"
          :success="deleteSuccess" :error="filesError"
          @upload="showUpload = true" @refresh="loadFiles()" @map="selectTab('map')"
          @preview="openPreview" @ask="askKnowledge({ fileId: $event.id })" @reindex="reindexFile" @remove="confirmDelete"
          @remove-all="confirmDeleteAllFiles" @notice="notify" />

        <section v-if="activeTab === 'retrieval'" class="kbw-workspace-section">
          <div class="kbw-workspace-heading">
            <div>
              <span class="kbw-eyebrow">RETRIEVAL LAB</span>
              <h2>检索测试</h2>
              <p>对当前知识库执行真实向量检索，检查召回内容与排序。</p>
            </div>
            <span class="kbw-module-status"><CheckCircle2 :size="14" /> 已接入后端</span>
          </div>

          <div class="kbw-split-layout">
            <article class="kbw-panel-card kbw-query-card">
              <div class="kbw-panel-title">
                <div><ScanSearch :size="17" /><strong>测试查询</strong></div>
                <span>配置</span>
              </div>
              <label class="kbw-field">
                <span>问题</span>
                <textarea v-model="retrievalQuery" rows="6" placeholder="输入一个真实问题，例如：这份文档的核心结论是什么？"></textarea>
              </label>
              <div class="kbw-field">
                <span>检索模式</span>
                <div class="kbw-mode-switch">
                  <button
                    type="button"
                    class="kbw-mode-btn"
                    :class="{ 'is-active': retrievalMode === 'basic' }"
                    @click="retrievalMode = 'basic'"
                  >基础向量</button>
                  <button type="button" class="kbw-mode-btn" :class="{ 'is-active': retrievalMode === 'hybrid' }"
                    @click="retrievalMode = 'hybrid'">混合检索</button>
                  <button
                    type="button"
                    class="kbw-mode-btn"
                    :class="{ 'is-active': retrievalMode === 'enhanced' }"
                    @click="retrievalMode = 'enhanced'"
                  >增强检索</button>
                </div>
                <small v-if="retrievalMode === 'hybrid'">与普通知识库问答首检一致。向量与 BM25 按排名融合，阈值仅过滤向量候选。</small>
                <small v-if="retrievalMode === 'enhanced'">走查询分解 + 四路并行检索 + 图谱融合重排，相似度阈值对融合后的知识块评分生效。</small>
              </div>
              <div class="kbw-field-grid">
                <label class="kbw-field">
                  <span>Top K</span>
                  <select v-model.number="retrievalTopK">
                    <option :value="3">3</option>
                    <option :value="5">5</option>
                    <option :value="10">10</option>
                    <option :value="20">20</option>
                  </select>
                </label>
                <label class="kbw-field">
                  <span>最低相似度</span>
                  <select v-model.number="retrievalThreshold">
                    <option :value="0">不过滤</option>
                    <option :value="0.3">0.30</option>
                    <option :value="0.5">0.50</option>
                    <option :value="0.7">0.70</option>
                  </select>
                </label>
              </div>
              <BaseButton variant="primary" class="kbw-primary-button is-wide" @click="runRetrievalPreview" :loading="retrievalLoading">
                <template #icon><Play :size="14" /></template> {{ retrievalLoading ? '检索中' : '开始测试' }}
              </BaseButton>
            </article>

            <article class="kbw-panel-card kbw-contract-card">
              <div class="kbw-panel-title">
                <div><Braces :size="17" /><strong>请求预览</strong></div>
                <span>供后端接入</span>
              </div>
              <pre>{{ retrievalContract }}</pre>
              <div class="kbw-contract-foot">
                <Info :size="14" />
                <span>请求只会检索当前知识库，不会读取其他知识库的内容。</span>
              </div>
            </article>
          </div>

          <article class="kbw-panel-card kbw-result-panel">
            <div class="kbw-panel-title">
              <div><ListFilter :size="17" /><strong>{{ retrievalRun?.mode === 'enhanced' ? '增强检索结果' : '召回结果' }}</strong></div>
              <span v-if="retrievalRun">{{ retrievalRun.total }} 条 · {{ retrievalRun.elapsed_ms }} ms</span>
              <span v-else>0 条</span>
            </div>
            <div v-if="retrievalLoading" class="kbw-result-empty">
              <LoaderCircle :size="28" class="spin" />
              <strong>正在执行检索</strong>
              <span>{{ retrievalMode === 'enhanced' ? '正在查询分解、四路并行检索并融合重排。' : '正在生成查询向量并从当前知识库召回内容。' }}</span>
            </div>
            <div v-else-if="retrievalError" class="kbw-result-empty">
              <CircleAlert :size="28" />
              <strong>检索失败</strong>
              <span>{{ retrievalError }}</span>
              <BaseButton class="kbw-secondary-button" @click="runRetrievalPreview">重新测试</BaseButton>
            </div>
            <div v-else-if="!hasRetrievalResult" class="kbw-result-empty">
              <Waypoints :size="28" />
              <strong>{{ retrievalAttempted ? '没有符合条件的召回结果' : '等待一次测试查询' }}</strong>
              <span>{{ retrievalAttempted ? '可以降低最低相似度或换一个更贴近文档内容的问题。' : '结果区将展示命中文件、分块正文、相似度、排名和耗时。' }}</span>
            </div>
            <div v-else-if="retrievalRun?.mode === 'enhanced'" class="kbw-enhanced-results">
              <div v-if="retrievalRun.query_decomposition" class="kbw-decomp-card">
                <div class="kbw-decomp-head">
                  <strong>查询分解</strong>
                  <span class="kbw-decomp-tags">
                    <em>{{ retrievalRun.query_decomposition.query_type || 'unknown' }}</em>
                    <em>{{ retrievalRun.query_decomposition.complexity || 'unknown' }}</em>
                    <em v-if="retrievalRun.gap_rounds">缺口补充 {{ retrievalRun.gap_rounds }} 轮</em>
                  </span>
                </div>
                <div v-if="retrievalRun.query_decomposition.sub_questions?.length" class="kbw-decomp-row">
                  <span class="kbw-decomp-label">子问题</span>
                  <ul><li v-for="(sq, si) in retrievalRun.query_decomposition.sub_questions" :key="si">{{ sq }}</li></ul>
                </div>
                <div v-if="retrievalRun.query_decomposition.explicit_entities?.length" class="kbw-decomp-row">
                  <span class="kbw-decomp-label">实体</span>
                  <span>{{ retrievalRun.query_decomposition.explicit_entities.map(e => e.name).join('、') }}</span>
                </div>
                <div v-if="retrievalRun.query_decomposition.relation_patterns?.length" class="kbw-decomp-row">
                  <span class="kbw-decomp-label">关系模式</span>
                  <span>{{ retrievalRun.query_decomposition.relation_patterns.map(r => `${r.subject} → ${r.predicate} → ${r.object}`).join('；') }}</span>
                </div>
              </div>

              <div class="kbw-subq-tabs">
                <button
                  type="button"
                  class="kbw-subq-tab"
                  :class="{ 'is-active': selectedSubQuestion < 0 }"
                  @click="selectedSubQuestion = -1"
                >全部</button>
                <button
                  v-for="(sq, si) in (retrievalRun.query_decomposition?.sub_questions || [])"
                  :key="si"
                  type="button"
                  class="kbw-subq-tab"
                  :class="{ 'is-active': selectedSubQuestion === si }"
                  :title="sq"
                  @click="selectedSubQuestion = si"
                >子问题 {{ si + 1 }}</button>
              </div>

              <div v-if="!filteredBlocks.length" class="kbw-result-empty">
                <Waypoints :size="24" />
                <span>该子问题下没有可展示的知识块。</span>
              </div>

              <div v-for="(block, bi) in filteredBlocks" :key="block.block_id || bi" class="kbw-block-card">
                <header class="kbw-block-head">
                  <strong>知识块 #{{ bi + 1 }}</strong>
                  <span v-if="block.block_score != null">评分 {{ block.block_score }}</span>
                </header>
                <p v-if="block.summary" class="kbw-block-summary">{{ block.summary }}</p>
                <div v-if="block.sub_questions?.length" class="kbw-block-relations">
                  <span class="kbw-decomp-label">回答子问题</span>
                  <ul>
                    <li v-for="(sq, si) in block.sub_questions" :key="si">{{ sq }}</li>
                  </ul>
                </div>
                <div v-if="block.entities?.length" class="kbw-block-entities">
                  <span class="kbw-decomp-label">实体</span>
                  <span>{{ block.entities.join('、') }}</span>
                </div>
                <div v-if="block.relations?.length" class="kbw-block-relations">
                  <span class="kbw-decomp-label">关系</span>
                  <ul>
                    <li v-for="(r, ri) in block.relations" :key="ri">
                      {{ r.source || r.subject }} --{{ r.relation || r.predicate }}--> {{ r.target || r.object }}
                    </li>
                  </ul>
                </div>
                <div v-for="(doc, di) in block.docs" :key="di" class="kbw-block-doc">
                  <div class="kbw-block-doc-meta">
                    <span v-if="doc.retrieval_path" class="kbw-path-tag">{{ doc.retrieval_path }}</span>
                    <span v-if="doc.cross_path_hits > 1" class="kbw-path-tag">多路命中 ×{{ doc.cross_path_hits }}</span>
                    <span v-if="doc.graph_entities?.length" class="kbw-path-tag">图谱实体：{{ doc.graph_entities.join('、') }}</span>
                    <span v-if="doc.score != null" class="kbw-path-tag">相似度 {{ formatSimilarity(doc.score) }}</span>
                  </div>
                  <GraphPassage :hit="doc" :entities="entityIndex" @focus="locateEntity" />
                  <div v-if="linkedFile(doc)" class="hit-actions">
                    <button @click="previewHit(doc)"><FileText :size="14" />查看原文</button>
                    <button @click="askKnowledge({ fileId: linkedFile(doc), prompt: retrievalRun.query })"><Sparkles :size="14" />基于此文件提问</button>
                  </div>
                </div>
              </div>
            </div>
            <div v-else class="kbw-retrieval-results">
              <article v-for="hit in retrievalRun.results" :key="`${hit.rank}-${hit.file_id || hit.source || 'hit'}`" class="kbw-retrieval-hit">
                <header>
                  <div class="kbw-hit-source">
                    <span class="kbw-hit-rank">#{{ hit.rank }}</span>
                    <div>
                      <strong :title="hit.source || '未知来源'">{{ hit.source || '未知来源' }}</strong>
                      <small>
                        <template v-if="hit.chunk_index !== null && hit.chunk_index !== undefined">分块 {{ hit.chunk_index }}</template>
                        <template v-if="pageRange(hit)"> · {{ pageRange(hit) }}</template>
                        <template v-if="hit.parser_name"> · {{ parserDisplayName(hit.parser_name) }}</template>
                      </small>
                    </div>
                  </div>
                  <div class="kbw-hit-score">
                    <small>{{ retrievalRun.mode === 'hybrid' ? '排序分' : '相似度' }}</small>
                    <strong>{{ retrievalRun.mode === 'hybrid' ? Number(hit.score).toFixed(4) : formatSimilarity(hit.score) }}</strong>
                  </div>
                </header>
                <GraphPassage :hit="hit" :entities="entityIndex" @focus="locateEntity" />
                <div class="hit-actions">
                  <button v-if="linkedFile(hit)" @click="previewHit(hit)"><FileText :size="14" />查看原文</button>
                  <button @click="askKnowledge({ fileId: linkedFile(hit), prompt: retrievalRun.query })">
                    <Sparkles :size="14" />{{ linkedFile(hit) ? '基于此文件提问' : '在知识库中提问' }}
                  </button>
                </div>
                <footer v-if="hit.section_path || hit.retrieval_path">
                  <span v-if="hit.section_path">章节：{{ hit.section_path }}</span>
                  <span v-if="hit.retrieval_path">路径：{{ hit.retrieval_path }}</span>
                </footer>
              </article>
            </div>
          </article>
        </section>

        <section v-else-if="activeTab === 'graph'" class="kbw-workspace-section">
          <div class="kbw-workspace-heading">
            <div>
              <span class="kbw-eyebrow">KNOWLEDGE GRAPH</span>
              <h2>知识图谱</h2>
              <p>实体与关系网络：颜色区分实体类型，节点大小代表连接度，点击节点查看详情。</p>
            </div>
            <div class="kbw-heading-actions">
              <span v-if="filteredGraphData" class="kbw-module-status"><CheckCircle2 :size="14" /> {{ filteredGraphData.entities.length }} 实体 · {{ filteredGraphData.relations.length }} 关系</span>
              <BaseButton class="build-graph" :disabled="!!graphJob" @click="buildDialog = true">
                <Network :size="14" />{{ graphJob ? graphJob.message : '构建图谱' }}
              </BaseButton>
              <BaseButton class="kbw-secondary-button" @click="loadGraph"><RefreshCw :size="14" /> 刷新</BaseButton>
            </div>
          </div>

          <div class="kbw-graph-layout">
            <aside class="kbw-panel-card kbw-graph-filter">
              <div class="kbw-panel-title">
                <div><ListFilter :size="17" /><strong>按文件筛选</strong></div>
                <button type="button" class="kbw-filter-toggle" @click="toggleAllFiles">{{ allFilesSelected ? '清空' : '全选' }}</button>
              </div>
              <div v-if="fileOptions.length === 0" class="kbw-filter-empty">图谱暂无文件</div>
              <label v-for="f in fileOptions" :key="f" class="kbw-filter-item" :title="f || '未知文件'">
                <input type="checkbox" :value="f" v-model="selectedFiles" />
                <span class="kbw-filter-name">{{ f || '未知文件' }}</span>
              </label>
            </aside>
            <article class="kbw-panel-card kbw-graph-canvas">
              <div class="kbw-panel-title">
                <div><Network :size="17" /><strong>实体关系图</strong></div>
              </div>
              <div v-if="graphLoading" class="kbw-result-empty">
                <LoaderCircle :size="28" class="kbw-spin" />
                <span>正在加载图谱…</span>
              </div>
              <div v-else-if="graphError" class="kbw-result-empty">
                <CircleAlert :size="28" />
                <strong>加载失败</strong>
                <span>{{ graphError }}</span>
              </div>
              <div v-else-if="!graphData || !graphData.entities?.length" class="kbw-result-empty">
                <Network :size="28" />
                <strong>尚未抽取实体</strong>
                <span>上传并处理文件后，系统会自动抽取实体与关系。点击右上角「刷新」重新加载。</span>
              </div>
              <div v-else-if="!filteredGraphData?.entities?.length" class="kbw-result-empty">
                <ListFilter :size="28" />
                <strong>未勾选任何文件</strong>
                <span>在左侧「按文件筛选」中勾选文件后，图中会展示对应实体与关系。</span>
              </div>
              <div
                ref="graphContainer"
                v-show="graphData && graphData.entities?.length && filteredGraphData?.entities?.length && !graphLoading && !graphError"
                class="kbw-graph-stage"
              ></div>
            </article>
            <aside class="kbw-panel-card kbw-graph-sidebar">
              <div class="kbw-panel-title">
                <div><PanelRight :size="17" /><strong>图例与详情</strong></div>
              </div>
              <div class="kbw-graph-legend">
                <span v-for="(color, type) in graphTypeColors" :key="type" class="kbw-legend-item">
                  <i :style="{ background: color }"></i>{{ type }}
                </span>
              </div>
              <div v-if="graphNodeDetail" ref="nodeCard" tabindex="-1" class="kbw-node-detail">
                <strong>{{ graphNodeDetail.label }}</strong>
                <span class="kbw-node-type" :style="{ color: entityColor(graphNodeDetail.type) }">{{ graphNodeDetail.type }}</span>
                <div v-if="graphNodeDetail.source_file" class="kbw-node-source">
                  <i :style="{ background: fileColor(graphNodeDetail.source_file) }"></i>{{ graphNodeDetail.source_file }}
                </div>
                <p v-if="graphNodeDetail.description" class="kbw-node-desc">{{ graphNodeDetail.description }}</p>
                <div class="entity-evidence">
                  <small v-if="entityRecord?.source_chunks">来源分块 · {{ entityRecord.source_chunks }}</small>
                  <button v-for="(hit, i) in passages" :key="i" class="entity-snippet" :disabled="!linkedFile(hit)" @click="previewHit(hit)">
                    {{ hit.chunk_index != null ? '分块 ' + hit.chunk_index + ' · ' : '' }}{{ hit.content }}
                  </button>
                  <div class="hit-actions">
                    <button v-if="entityFile" @click="previewHit({ file_id: entityFile, content: passages[0]?.content })">查看原文</button>
                    <button @click="askEntity"><Sparkles :size="13" />{{ entityFile ? '基于文档提问' : '在库中提问' }}</button>
                    <button v-if="retrievalRun" @click="selectTab('retrieval')">返回检索</button>
                  </div>
                </div>
                <div class="kbw-node-neighbors">
                  <div class="kbw-neighbors-head">
                    <span>关联关系</span>
                    <em v-if="graphNodeDetail.neighborTotal != null">{{ graphNodeDetail.neighborTotal }}</em>
                  </div>
                  <div v-if="graphNodeDetail.neighborsLoading" class="kbw-neighbors-state">加载中…</div>
                  <div v-else-if="graphNodeDetail.neighborsError" class="kbw-neighbors-state is-error">{{ graphNodeDetail.neighborsError }}</div>
                  <div v-else-if="!graphNodeDetail.neighbors?.length" class="kbw-neighbors-state">暂无关联关系</div>
                  <ul v-else class="kbw-neighbors-list">
                    <li
                      v-for="(n, ni) in graphNodeDetail.neighbors"
                      :key="ni"
                      class="kbw-neighbor-item"
                      :title="(n.relation_description || '') + (n.source_file ? ' · 来自：' + n.source_file : '')"
                      role="button" tabindex="0" @keydown.enter.prevent="focusNeighbor(n)" @keydown.space.prevent="focusNeighbor(n)"
                      @click="focusNeighbor(n)"
                    >
                      <span class="kbw-neighbor-arrow" :class="n.direction">{{ n.direction === 'out' ? '→' : '←' }}</span>
                      <span class="kbw-neighbor-rel">{{ n.relation_type }}</span>
                      <i v-if="n.source_file" class="kbw-neighbor-dot" :style="{ background: fileColor(n.source_file) }"></i>
                      <span class="kbw-neighbor-name">{{ n.name }}</span>
                      <span class="kbw-neighbor-type" :style="{ color: entityColor(n.entity_type) }">{{ n.entity_type }}</span>
                    </li>
                  </ul>
                </div>
              </div>
              <div v-else class="kbw-sidebar-note">
                <Info :size="15" />
                <p><strong>提示</strong><span>点击实体聚焦并高亮其关联关系；拖拽旋转视角，滚轮缩放，右键平移。点击空白处复位。</span></p>
              </div>
            </aside>
          </div>
        </section>

        <section v-else-if="activeTab === 'map'" class="kbw-workspace-section">
          <div class="kbw-workspace-heading">
            <div>
              <span class="kbw-eyebrow">KNOWLEDGE MAP</span>
              <h2>知识导图</h2>
              <p>以知识库为根节点整理文件目录，后续可扩展到章节和知识点。</p>
            </div>
            <span class="kbw-module-status"><CircleDashed :size="14" /> 内容解析待接入</span>
          </div>
          <article class="kbw-panel-card kbw-map-card">
            <div class="kbw-map-root">
              <span><Database :size="19" /></span>
              <div><small>知识库</small><strong>{{ activeKb.name }}</strong></div>
            </div>
            <div v-if="fileList.length" class="kbw-map-branches">
              <div v-for="file in fileList" :key="file.id" class="kbw-map-branch">
                <i></i>
                <div>
                  <span><FileText :size="15" /></span>
                  <p><strong>{{ file.filename }}</strong><small>{{ statusLabel(file.status) }} · {{ formatNumber(file.chunk_count) }} 个分块</small></p>
                </div>
              </div>
            </div>
            <div v-else class="kbw-result-empty">
              <GitBranch :size="28" />
              <strong>暂无可整理的文件</strong>
              <span>上传文件后，这里会先显示文件级目录结构。</span>
            </div>
          </article>
        </section>

        <section v-else-if="activeTab === 'evaluation'" class="kbw-workspace-section">
          <EvaluationView :kb-id="activeKb.id" :kb-name="activeKb.name" />
        </section>

        <section v-else-if="activeTab === 'benchmarks'" class="kbw-workspace-section">
          <div class="kbw-workspace-heading">
            <div>
              <span class="kbw-eyebrow">EVALUATION STANDARD</span>
              <h2>评估基准</h2>
              <p>绑定评测数据集与指标组合，一键运行可复现的 RAG 评估。</p>
            </div>
            <div class="kbw-heading-actions">
              <BaseButton class="kbw-secondary-button" @click="loadBenchmarkData()" :loading="benchLoading">
                <template #icon><RefreshCw :size="14" /></template> 刷新
              </BaseButton>
              <BaseButton variant="primary" class="kbw-primary-button" @click="openBenchmarkCreate">
                <Plus :size="14" /> 新建基准
              </BaseButton>
            </div>
          </div>

          <div class="kbw-criteria-grid">
            <article v-for="criterion in benchMetrics" :key="criterion.id" class="kbw-criterion-card">
              <div>
                <span :title="criterion.available ? '' : criterion.unavailableReason">
                  <component :is="criterion.icon" :size="17" />
                </span>
                <button
                  class="kbw-toggle"
                  :class="{ active: criterion.enabled }"
                  :aria-pressed="criterion.enabled"
                  :disabled="!criterion.available"
                  :title="criterion.available ? '' : criterion.unavailableReason"
                  @click="criterion.enabled = !criterion.enabled"
                ><i></i></button>
              </div>
              <strong>{{ criterion.name }}</strong>
              <p>{{ criterion.description }}</p>
              <small>{{ criterion.group }}<template v-if="!criterion.available"> · 需配置</template></small>
            </article>
          </div>

          <article class="kbw-panel-card kbw-baseline-card">
            <div class="kbw-panel-title">
              <div><ClipboardCheck :size="17" /><strong>基准列表</strong></div>
              <span>{{ benchList.length }} 个</span>
            </div>

            <div v-if="benchLoading && !benchList.length" class="kbw-table-state">
              <LoaderCircle :size="20" class="spin" /> 正在读取基准
            </div>

            <div v-else-if="benchList.length === 0" class="kbw-result-empty">
              <FileQuestion :size="28" />
              <strong>还没有评估基准</strong>
              <span>先在「RAG 评估」页保存评测集，再点「新建基准」把数据集与指标组合保存为可复用标准。</span>
              <BaseButton class="kbw-secondary-button" @click="selectTab('evaluation')">去准备评测集</BaseButton>
            </div>

            <div v-else class="kbw-table-wrap">
              <table class="kbw-file-table">
                <thead>
                  <tr>
                    <th>名称</th>
                    <th>版本</th>
                    <th>状态</th>
                    <th>评测集</th>
                    <th>启用指标</th>
                    <th>模式 · Top K</th>
                    <th>更新时间</th>
                    <th><span class="sr-only">操作</span></th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="bench in benchList" :key="bench.id">
                    <td>
                      <span class="kbw-file-link" as="span">
                        <span><ClipboardCheck :size="16" /></span>
                        <span>
                          <strong>{{ bench.name }}</strong>
                          <small>{{ bench.description || '—' }}</small>
                        </span>
                      </span>
                    </td>
                    <td>v{{ bench.version }}</td>
                    <td>
                      <span :class="['kbw-status-badge', bench.status === 'active' ? 'completed' : 'failed']">
                        <i></i>{{ benchStatusLabel(bench.status) }}
                      </span>
                    </td>
                    <td>{{ benchDatasetName(bench.dataset_id) }}</td>
                    <td>{{ benchMetricSummary(bench) }}</td>
                    <td>{{ ({ basic: '向量', hybrid: '混合', enhanced: '增强' })[bench.retrieval_config?.mode] || '向量' }} · {{ bench.retrieval_config?.top_k ?? '—' }}</td>
                    <td>{{ formatDate(bench.updated_at) }}</td>
                    <td>
                      <button
                        class="kbw-icon-button"
                        :class="{ 'is-busy': benchRunningId === bench.id }"
                        :title="bench.status === 'archived' ? '归档基准不能运行' : '运行基准'"
                        :disabled="benchRunningId === bench.id || bench.status === 'archived'"
                        @click="runBenchmark(bench)"
                      >
                        <LoaderCircle v-if="benchRunningId === bench.id" :size="15" class="spin" />
                        <Play v-else :size="15" />
                      </button>
                      <button
                        class="kbw-icon-button"
                        title="复制基准"
                        :disabled="bench.status === 'archived'"
                        @click="duplicateBenchmark(bench)"
                      >
                        <Copy :size="15" />
                      </button>
                      <button class="kbw-icon-danger" title="删除基准" @click="confirmBenchmarkDelete(bench)">
                        <Trash2 :size="15" />
                      </button>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </article>
        </section>
      </main>
    </template>

    <BaseDialog v-if="showCreate" class="kbw-modal" title="新建知识库" :icon="Database" :locked="creating" @cancel="showCreate = false">
      <template #description>创建后即可进入详情页上传文件。</template>
      <label class="kbw-field">
        <span>名称</span>
        <input v-model="newKb.name" autofocus type="text" maxlength="80" placeholder="例如：产品技术文档" @keyup.enter="createKb" />
      </label>
      <label class="kbw-field">
        <span>描述（可选）</span>
        <textarea v-model="newKb.description" rows="3" maxlength="300" placeholder="说明这个知识库收录什么内容"></textarea>
      </label>
      <p v-if="createError" class="kbw-form-error" role="alert">{{ createError }}</p>
      <template #actions>
        <BaseButton class="kbw-secondary-button" :disabled="creating" @click="showCreate = false">取消</BaseButton>
        <BaseButton variant="primary" class="kbw-primary-button" :disabled="!newKb.name.trim()" @click="createKb" :loading="creating">
          <template #icon><Plus :size="14" /></template> {{ creating ? '创建中' : '创建知识库' }}
        </BaseButton>
      </template>
    </BaseDialog>

    <BaseDialog v-if="showEdit" class="kbw-modal" title="编辑知识库" :icon="Pencil" :locked="saving" @cancel="showEdit = false">
      <template #description>修改「{{ activeKb?.name }}」的名称与描述。</template>
      <label class="kbw-field">
        <span>名称</span>
        <input v-model="editForm.name" autofocus type="text" maxlength="80" placeholder="例如：产品技术文档" @keyup.enter="saveKb" />
      </label>
      <label class="kbw-field">
        <span>描述（可选）</span>
        <textarea v-model="editForm.description" rows="3" maxlength="300" placeholder="说明这个知识库收录什么内容"></textarea>
      </label>
      <p v-if="editError" class="kbw-form-error" role="alert">{{ editError }}</p>
      <template #actions>
        <BaseButton variant="destructive" class="kbw-secondary-button is-danger kb-delete" :disabled="saving" @click="showEdit = false; confirmDeleteKb()">
          <Trash2 :size="14" /> 删除知识库
        </BaseButton>
        <BaseButton class="kbw-secondary-button" :disabled="saving" @click="showEdit = false">取消</BaseButton>
        <BaseButton variant="primary" class="kbw-primary-button" :disabled="!editForm.name.trim()" @click="saveKb" :loading="saving">
          <template #icon><CheckCircle2 :size="14" /></template> {{ saving ? '保存中' : '保存修改' }}
        </BaseButton>
      </template>
    </BaseDialog>

    <BaseDialog v-if="buildDialog" title="构建知识图谱" :icon="Network" @cancel="buildDialog = false">
      将对「{{ activeKb.name }}」已入库的分块调用模型抽取实体和关系，可能产生模型费用。构建期间可以继续使用其他页面。
      <template #actions>
        <BaseButton autofocus @click="buildDialog = false">取消</BaseButton>
        <BaseButton variant="primary" @click="buildGraph">开始构建</BaseButton>
      </template>
    </BaseDialog>
    <BaseDialog v-if="showUpload" class="kbw-modal" title="上传文件" :icon="FileUp" @cancel="closeUpload">
      <template #description>上传到「{{ activeKb?.name }}」</template>
      <label
        class="file-label kbw-dropzone"
        :class="{ 'file-label--dragover': dragOver, 'file-label--has-file': uploadFiles.length }"
        @dragover.prevent="onDragOver"
        @dragleave.prevent="onDragLeave"
        @drop.prevent="onDrop"
      >
        <input type="file" multiple :disabled="uploading" :accept="ACCEPT_EXTS.join(',')" aria-label="选择上传文件" @change="onFileSelect" />
        <span v-if="!uploadFiles.length" class="file-label-hint">
          <UploadCloud :size="23" class="file-label-icon" />
          <strong>{{ dragOver ? '松开以上传' : '点击选择或拖拽文件到这里' }}</strong>
          <em>支持一次选择/拖拽多个文件 · TXT、MD、PDF、DOCX 与常见图片</em>
        </span>
        <span v-else class="kbw-selected-files">
          <span v-for="(item, fi) in uploadFiles" :key="fi" class="kbw-selected-file" :class="'is-' + item.status">
            <FileText :size="18" />
            <span class="kbw-selected-file-text">
              <strong>{{ item.file.name }}</strong>
              <small>{{ uploadFileStatusLabel(item) }}</small>
            </span>
            <span v-if="item.status === 'done'" class="kbw-file-state is-ok">完成</span>
            <span v-else-if="item.status === 'failed'" class="kbw-file-state is-error">失败</span>
            <button
              v-if="!uploading && item.status !== 'done'"
              type="button"
              class="kbw-file-remove"
              :title="`移除 ${item.file.name}`"
              @click.stop.prevent="removeUploadFile(fi)"
            ><X :size="12" /></button>
          </span>
          <em class="kbw-selected-count">共 {{ uploadFiles.length }} 个文件，并行上传</em>
        </span>
      </label>
      <div class="kbw-parser-picker">
        <div class="kbw-parser-picker-heading">
          <strong>文档解析器</strong>
          <span>图片和 PDF · {{ engineLabel }}</span>
        </div>
        <div class="kbw-parser-options" role="radiogroup" aria-label="选择文档解析器">
          <label
            v-for="option in parserOptions"
            :key="option.value"
            :class="[
              'kbw-parser-option',
              { 'is-selected': uploadParserChoice === option.value, 'is-disabled': !parserOptionAvailable(option.value) },
            ]"
          >
            <input
              v-model="uploadParserChoice"
              type="radio"
              name="document-parser"
              :value="option.value"
              :disabled="uploading || !parserOptionAvailable(option.value)"
            />
            <span><strong>{{ option.label }}</strong><small>{{ option.description }}</small></span>
          </label>
        </div>
      </div>
      <div v-if="uploading || uploadPhase !== 'idle'" class="upload-progress">
        <div class="upload-progress-label"><span>{{ progressLabel }}</span><span>{{ displayProgress }}%</span></div>
        <div class="progress-track">
          <div
            class="progress-fill"
            :class="{ indeterminate: uploadPhase === 'indexing' && indexProgress === 0, failed: uploadPhase === 'failed' }"
            :style="{ width: `${displayProgress}%` }"
          ></div>
        </div>
        <div v-if="uploadParser?.parser_name" class="kbw-upload-parser" :title="parserDetails(uploadParser)">
          <span>当前解析器</span>
          <strong>{{ parserLabel(uploadParser) }}</strong>
          <small v-if="uploadParser.parser_version">v{{ uploadParser.parser_version }}</small>
          <small v-if="uploadParser.parser_backend">{{ uploadParser.parser_backend }}</small>
          <small v-if="uploadParser.parser_task_id">任务 {{ shortId(uploadParser.parser_task_id) }}</small>
        </div>
        <div v-if="uploadPhase === 'indexing'" class="kbw-live-progress-meta">
          <span><i></i>{{ stageLabel(uploadParser?.processing_stage) }}</span>
          <span v-if="uploadParser?.progress_total">
            {{ uploadParser.progress_current }}/{{ uploadParser.progress_total }} 项
          </span>
          <span>已用时 {{ formatDuration(uploadElapsedSeconds) }}</span>
        </div>
        <p v-if="uploadConnectionIssue" class="kbw-progress-warning">
          暂时无法获取最新进度，正在自动重试；后台任务不会因此中断。
        </p>
        <p v-else-if="uploadProgressIdleSeconds >= 30 && uploadPhase === 'indexing'" class="kbw-progress-hint">
          当前步骤已运行 {{ formatDuration(uploadProgressIdleSeconds) }}，复杂文档或模型调用可能需要更长时间。
        </p>
      </div>
      <p v-if="uploadMsg" :class="['kbw-inline-notice', uploadOk ? 'is-success' : 'is-error']">{{ uploadMsg }}</p>
      <template #actions>
        <BaseButton class="kbw-secondary-button" @click="closeUpload">
          {{ uploading ? '后台继续' : '关闭' }}
        </BaseButton>
        <BaseButton variant="primary" class="kbw-primary-button" :disabled="!uploadFiles.length" @click="doUpload" :loading="uploading">
          <template #icon><Upload :size="14" /></template> {{ uploading ? '处理中' : `上传并索引${uploadFiles.length > 1 ? `（${uploadFiles.length} 个）` : ''}` }}
        </BaseButton>
      </template>
    </BaseDialog>

    <KnowledgeFilePreview
      v-if="previewFile"
      :key="previewFile.id"
      :kb-id="previewFile.kbId"
      :file-id="previewFile.id"
      :filename="previewFile.filename"
      :file-type="previewFile.file_type"
      :char-count="previewFile.char_count"
      :drawer="!!previewFile.excerpt" :page="previewFile.page" :excerpt="previewFile.excerpt" @ask="askKnowledge"
      @close="closePreview"
    />

    <BaseConfirmDialog v-if="showDeleteConfirm" title="删除文件" :action="doDelete"
      @cancel="showDeleteConfirm = false">
      确定删除「<strong>{{ deleteTarget?.filename }}</strong>」吗？源文件和对应向量索引都会被删除。此操作不可恢复。
    </BaseConfirmDialog>

    <BaseConfirmDialog v-if="showKbDeleteConfirm" title="删除知识库" :action="doDeleteKb"
      @cancel="showKbDeleteConfirm = false">
      确定删除知识库「<strong>{{ activeKb?.name }}</strong>」吗？其中 {{ fileList.length }} 个文件、向量索引和图谱数据都会被删除，且不可恢复。
    </BaseConfirmDialog>

    <BaseConfirmDialog v-if="showFilesDeleteConfirm" title="删除全部文件" :action="doDeleteAllFiles"
      @cancel="showFilesDeleteConfirm = false">
      确定删除「<strong>{{ activeKb?.name }}</strong>」中全部 {{ fileList.length }} 个文件吗？对应的向量索引、图谱数据和源文件都会被删除，知识库本身会保留。此操作不可恢复。
    </BaseConfirmDialog>

    <BaseDialog v-if="showBenchCreate" class="kbw-modal" title="新建评估基准" :icon="ClipboardCheck" :locked="benchCreating" @cancel="showBenchCreate = false">
      <template #description>把评测集与指标组合保存为可复用标准。</template>
      <label class="kbw-field">
        <span>名称</span>
        <input v-model="benchForm.name" autofocus type="text" maxlength="80" placeholder="例如：法律检索-严格基线" @keyup.enter="createBenchmark" />
      </label>
      <label class="kbw-field">
        <span>描述（可选）</span>
        <textarea v-model="benchForm.description" rows="2" maxlength="300" placeholder="说明这个基准的用途"></textarea>
      </label>
      <label class="kbw-field">
        <span>评测集（先在「RAG 评估」页保存）</span>
        <select v-model="benchForm.datasetId">
          <option value="" disabled>选择评测集</option>
          <option v-for="ds in benchDatasets" :key="ds.id" :value="ds.id">
            {{ ds.name }}（v{{ ds.version }} · {{ ds.case_count }} 条）
          </option>
        </select>
      </label>
      <label class="kbw-field">
        <span>检索模式</span>
        <select v-model="benchForm.mode">
          <option value="basic">基础向量</option><option value="hybrid">混合检索</option>
          <option value="enhanced">增强检索（会调用生成模型）</option>
        </select>
      </label>
      <label class="kbw-field">
        <span>返回条数 top_k（1-20）</span>
        <input v-model.number="benchForm.topK" type="number" min="1" max="20" />
      </label>
      <p v-if="benchFormError" class="kbw-form-error" role="alert">{{ benchFormError }}</p>
      <template #actions>
        <BaseButton class="kbw-secondary-button" :disabled="benchCreating" @click="showBenchCreate = false">取消</BaseButton>
        <BaseButton
          variant="primary" class="kbw-primary-button"
          :disabled="!benchForm.name.trim() || !benchForm.datasetId"
          @click="createBenchmark"
         :loading="benchCreating">
          <template #icon><Plus :size="14" /></template> {{ benchCreating ? '创建中' : '创建基准' }}
        </BaseButton>
      </template>
    </BaseDialog>

    <BaseConfirmDialog v-if="showBenchDeleteConfirm" title="删除基准" :action="doDeleteBenchmark"
      @cancel="showBenchDeleteConfirm = false">
      确定删除「<strong>{{ benchDeleteTarget?.name }}</strong>」吗？已保存的运行结果会保留，但会失去与该基准的关联。此操作不可恢复。
    </BaseConfirmDialog>

  </div>
</template>

<script setup>
import BaseButton from '../components/ui/BaseButton.vue'
import BaseOverview from '../components/ui/BaseOverview.vue'
import { useStorage } from '@vueuse/core'
import { useTaskCenter } from '../composables/useTaskCenter'
import GraphPassage from '../components/GraphPassage.vue'
import BaseSearch from '../components/ui/BaseSearch.vue'
import BaseState from '../components/ui/BaseState.vue'
import BaseDialog from '../components/ui/BaseDialog.vue'
import BaseConfirmDialog from '../components/ui/BaseConfirmDialog.vue'
import BaseTabs from '../components/ui/BaseTabs.vue'
import { notifyKey } from '../composables/useToasts'
import { inject, computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { theme } from '../utils/theme'
import { useRoute, useRouter } from 'vue-router'
import {
  ArrowLeft, Braces, CalendarDays, CheckCircle2,
  ChevronRight, CircleAlert, CircleDashed, ClipboardCheck, Copy, Database,
  FileQuestion, FileStack, FileText, FileUp, GitBranch, Info,
  Layers3, LayoutGrid, List, ListFilter, LoaderCircle, Network, PanelRight, Pencil,
  Play, Plus, RefreshCw, ScanSearch, SearchX, Sparkles, Trash2, Upload,
  UploadCloud, Waypoints, X,
} from 'lucide-vue-next'
import api from '../api'
import { createUploadQueue, uploadErrorMessage } from '../utils/upload-queue.js'
import KnowledgeFilePreview from '../components/KnowledgeFilePreview.vue'
import KnowledgeFiles from '../components/KnowledgeFiles.vue'
import { parserLabel, parserDetails, stageLabel } from '../utils/kb-files.js'
import EvaluationView from './EvaluationView.vue'

const route = useRoute()
import { useChatStore } from '../stores/chat'
const chatStore = useChatStore()
const router = useRouter()
function askKnowledge({ fileId, prompt = '' } = {}) {
  const baseId = activeKb.value?.id
  if (!baseId) return
  previewFile.value = null
  // Keep document text in this transient draft, never in the route or browser history.
  const draft = chatStore.startNewConversation(chatStore.activeWorkspaceId)
  draft.question = { baseId, fileId, prompt }
  router.push({ name: 'Chat' })
}

function previewHit(hit) {
  const fileId = linkedFile(hit)
  const file = fileList.value.find(item => item.id === fileId)
  previewFile.value = {
    ...file, id: fileId, kbId: activeKb.value.id, filename: file?.filename || hit.source,
    excerpt: hit.content, page: hit.page_start || hit.metadata?.page_start,
  }
}

const tabItems = [
  { id: 'files', label: '文件管理' },
  { id: 'retrieval', label: '检索测试' },
  { id: 'graph', label: '知识图谱' },
  { id: 'evaluation', label: '评估' },
]
const validTabs = new Set([...tabItems.map(tab => tab.id), 'map', 'benchmarks'])
const currentTabGroup = computed(() => {
  if (activeTab.value === 'map') return 'files'
  if (activeTab.value === 'benchmarks') return 'evaluation'
  return activeTab.value
})

const kbList = ref([])
const activeKb = ref(null)
const activeTab = ref('files')

// ── 知识图谱 ──────────────────────────────────────────────────────────
const graphData = ref(null)
const graphLoading = ref(false)
const graphError = ref('')
const graphContainer = ref(null)
const graphNodeDetail = ref(null)
let graphChart = null
let graphObserver = null
let graphRenderer = null
let graphRequest = 0

function disposeGraph() {
  graphObserver?.disconnect()
  graphObserver = null
  graphChart?.dispose()
  graphChart = null
}

const PALETTE = ['#5b8def', '#34c77b', '#f5a623', '#e45b5b', '#9b6bf0', '#2ab8c2', '#e05ba0', '#8a9b6b', '#6b8f9b', '#c2a05b', '#8d6e63', '#5c6bc0', '#26a69a', '#ec407a', '#7cb342', '#ab47bc']

// 文件描边色（2026-08-25）：黄金角色相分布。
// 黄金角 ≈ 137.508°（360° × (1 - 1/φ)）保证任意 N 个文件在色环上近似均匀散布，
// 新增文件时已有文件的颜色不变（新文件落入空隙）——可无限扩展且始终清晰；
// 固定中等饱和度/亮度（s=0.68, l=0.52）：柔和不刺眼、白底可读、观感和谐。
const GOLDEN_ANGLE = 137.508

function hslToHex(h, s, l) {
  h = ((h % 360) + 360) % 360
  const a = s * Math.min(l, 1 - l)
  const f = (n) => {
    const k = (n + h / 30) % 12
    const c = l - a * Math.max(Math.min(k - 3, 9 - k, 1), -1)
    return Math.round(255 * c).toString(16).padStart(2, '0')
  }
  return `#${f(0)}${f(8)}${f(4)}`
}

function fileColorFor(index) {
  return hslToHex(index * GOLDEN_ANGLE, 0.62, 0.55)
}

// 从实际图谱数据动态统计实体类型并分配颜色（通用：不预设任何领域类型）
const graphTypeColors = computed(() => {
  const types = []
  const seen = new Set()
  for (const e of (graphData.value?.entities || [])) {
    const t = e.entity_type || 'other'
    if (!seen.has(t)) { seen.add(t); types.push(t) }
  }
  const map = {}
  types.forEach((t, i) => { map[t] = PALETTE[i % PALETTE.length] })
  return map
})

function entityColor(type) {
  return graphTypeColors.value[type] || '#9aa0a6'
}

// 来源文件 → 专属色（2026-08-25）：同名不同文件的实体用文件色描边区分。
// 从实际返回数据的 source_file 动态生成，不预设任何文件名；空来源归「未知文件」灰。
const fileColors = computed(() => {
  const files = []
  const seen = new Set()
  for (const e of (graphData.value?.entities || [])) {
    const f = e.source_file || ''
    if (!seen.has(f)) { seen.add(f); files.push(f) }
  }
  const map = {}
  files.forEach((f, i) => {
    map[f] = f ? fileColorFor(i) : '#b9bec4'
  })
  return map
})

function fileColor(sourceFile) {
  return fileColors.value[sourceFile || ''] || '#b9bec4'
}

// ── 按文件筛选（2026-08-25）：勾选 = 图中展示该文件的实体与关系 ──────────
// 文件列表从图谱数据的 source_file 动态生成（实体+关系双向收集，保证即使
// 结构类实体被后端过滤，有关系的文件仍出现在选项里）；无 source_file 的数据
// 不产生选项且永远不展示（2026-08-27：老数据已回填归属，剩余 NULL 直接隐藏）。
// 过滤在前端完成（数据已全量返回），切换勾选只重渲染 echarts，不重新请求。
const fileOptions = computed(() => {
  const files = []
  const seen = new Set()
  const push = (f) => {
    const key = f || ''
    if (key && !seen.has(key)) { seen.add(key); files.push(key) }
  }
  for (const e of (graphData.value?.entities || [])) push(e.source_file)
  for (const r of (graphData.value?.relations || [])) push(r.source_file)
  return files
})
const selectedFiles = ref([])
// 文件列表变化（切换知识库/刷新图谱）→ 重置为全选；内容相同则保留用户勾选
watch(fileOptions, (opts) => {
  const cur = [...selectedFiles.value].sort().join('|')
  const next = [...opts].sort().join('|')
  if (cur !== next) selectedFiles.value = [...opts]
}, { immediate: true })
const allFilesSelected = computed(() =>
  fileOptions.value.length > 0 && selectedFiles.value.length === fileOptions.value.length
)
function toggleAllFiles() {
  selectedFiles.value = allFilesSelected.value ? [] : [...fileOptions.value]
}
// 过滤后的图谱数据（实体/关系按 source_file 归属过滤）。
// 全不选 = 明确不想看任何文件 → 空图（配合「未勾选任何文件」空态提示，数量归零）。
// 无 source_file 的数据（无法归属）一律过滤，不进入图与统计。
// 同 key 去重（实体=文件+名，关系=文件+源+类型+目标）：数据层如有残留重复，
// 统计与渲染仍保持一致（2026-08-27，与后端抽取去重口径一致）。
const filteredGraphData = computed(() => {
  const data = graphData.value
  if (!data) return null
  if (selectedFiles.value.length === 0) {
    return { entities: [], relations: [] }
  }
  const sel = new Set(selectedFiles.value)
  const seenE = new Set()
  const seenR = new Set()
  return {
    entities: data.entities.filter((e) => {
      if (!e.source_file || !sel.has(e.source_file)) return false
      const k = JSON.stringify([e.source_file, e.name])
      if (seenE.has(k)) return false
      seenE.add(k)
      return true
    }),
    relations: data.relations.filter((r) => {
      if (!r.source_file || !sel.has(r.source_file)) return false
      const k = JSON.stringify([r.source_file, r.source_entity, r.relation_type, r.target_entity])
      if (seenR.has(k)) return false
      seenR.add(k)
      return true
    }),
  }
})
watch(selectedFiles, () => {
  if (graphData.value && !graphLoading.value) renderGraph(filteredGraphData.value)
}, { flush: 'post' })

// 节点/边的内部唯一键：source_file::name（source_file 缺失时退化为 name）。
// ECharts 图用 id 做唯一标识，label 仍显示纯名——内部隔离、展示精简。
function graphKey(sourceFile, name) {
  return sourceFile ? `${sourceFile}::${name}` : name
}

const tasks = useTaskCenter()
const detailScroll = ref(null)
const nodeCard = ref(null)
let retrievalScroll = 0
watch(activeTab, (tab, previous) => {
  if (previous === 'retrieval') retrievalScroll = detailScroll.value?.scrollTop || 0
  nextTick(() => {
    if (detailScroll.value && tab === activeTab.value) detailScroll.value.scrollTop = tab === 'retrieval' ? retrievalScroll : 0
  })
})
const entityIndex = ref([])
let pendingEntity = null
const graphJob = computed(() => tasks.running.value.find(j => j.kind === 'graph' && j.target.kb === activeKb.value?.id))
const buildDialog = ref(false)

async function buildGraph() {
  const kb = activeKb.value
  if (!kb || graphJob.value) return
  buildDialog.value = false
  const job = tasks.start('graph', kb.name, { kb: kb.id, tab: 'graph' }, '正在提交图谱构建')
  try {
    const result = await api.post('/knowledge/bases/' + kb.id + '/graph/build', new FormData())
    notify('图谱构建已提交，可在任务中心查看进度。')
    await tasks.follow(job, result.run_id)
    if (job.state === 'failed') notify(job.message, 'error')
  } catch (err) {
    const detail = err.response?.data?.detail
    tasks.finish(job, 'failed', typeof detail === 'string' ? detail : '图谱构建未能提交。')
    notify(job.message, 'error')
  }
}
watch(graphJob, (current, previous) => {
  if (!current && previous?.state === 'done' && previous.target.kb === activeKb.value?.id) {
    if (activeTab.value === 'graph') loadGraph()
    else if (retrievalRun.value) loadEntities()
  }
})
async function loadEntities() {
  const kb = activeKb.value?.id
  const revision = retrievalRequestRevision
  try {
    const result = await api.get('/knowledge/bases/' + kb + '/graph', { limit: 300 })
    if (kb === activeKb.value?.id && revision === retrievalRequestRevision) entityIndex.value = result.entities || []
  } catch { /* Retrieval remains useful without graph data. */ }
}
function linkedFile(hit) {
  const id = hit.file_id || hit.metadata?.file_id
  if (id) return id
  const matches = fileList.value.filter(f => f.filename === hit.source && f.status === 'completed')
  return matches.length === 1 ? matches[0].id : null
}
function locateEntity(entity) {
  pendingEntity = entity
  selectTab('graph')
}
const entityRecord = computed(() => {
  const detail = graphNodeDetail.value
  return detail && graphData.value?.entities.find(e => e.source_file === detail.source_file && e.name === detail.label)
})
const entityFile = computed(() => linkedFile({ source: graphNodeDetail.value?.source_file }))
const passages = computed(() => {
  const detail = graphNodeDetail.value
  const run = retrievalRun.value
  if (!detail || !run || !detail.source_file) return []
  const docs = run.mode === 'enhanced' ? run.knowledge_blocks.flatMap(block => block.docs) : run.results
  return docs.filter(d => d.source === detail.source_file && d.content?.includes(detail.label))
})
function askEntity() {
  askKnowledge({ fileId: entityFile.value, prompt: '请结合原文解释「' + graphNodeDetail.value.label + '」及其关联关系，并标注依据。' })
}

async function loadGraph() {
  const kbId = activeKb.value?.id
  if (!kbId) return
  const request = ++graphRequest
  graphLoading.value = true
  graphError.value = ''
  graphNodeDetail.value = null
  try {
    const [renderer, data] = await Promise.all([
      import('../utils/knowledge-graph.js'),
      api.get(`/knowledge/bases/${kbId}/graph`, { limit: 300 }),
    ])
    if (request !== graphRequest) return
    graphRenderer = renderer
    graphData.value = data
    graphLoading.value = false
    // The post-flush watcher renders once the newly selected files are visible.
    selectedFiles.value = fileOptions.value
    entityIndex.value = data.entities || []
    const requested = pendingEntity
    pendingEntity = null
    if (requested) {
      await nextTick()
      if (request !== graphRequest) return
      const entity = data.entities.find(e => e.name === requested.name && e.source_file === requested.source_file)
      if (entity) {
        focusNeighbor(entity)
        await nextTick()
        nodeCard.value?.focus({ preventScroll: true })
        nodeCard.value?.scrollIntoView({ block: 'nearest' })
      }
      else notify('当前图谱中没有找到这个实体。', 'info')
    }
  } catch (e) {
    if (request === graphRequest) graphError.value = e.response?.data?.detail || '图谱加载失败，请稍后重试。'
  } finally {
    if (request === graphRequest) graphLoading.value = false
  }
}

watch(theme, () => {
  if (graphChart) graphChart.setOption({ series: [graphPalette()] })
})

function graphPalette() {
  const palette = getComputedStyle(document.documentElement)
  const ink = name => palette.getPropertyValue('--' + name).trim()
  return {
    label: { color: ink('gray-800') },
    lineStyle: { color: ink('gray-300') },
    edgeLabel: { color: ink('gray-500') },
    itemStyle: { borderColor: ink('gray-0') },
    emphasis: { lineStyle: { color: ink('accent') }, label: { color: ink('foreground') } },
  }
}

function renderGraph(data) {
  disposeGraph()
  if (!data?.entities?.length || !graphRenderer) return
  try {
    drawGraph(data)
  } catch (error) {
    disposeGraph()
    graphError.value = '图谱渲染失败：' + error.message
  }
}

function drawGraph(data) {
  const el = graphContainer.value
  if (!el) return
  // Sidebars and cached routes can resize the graph without a window resize.
  graphObserver = new ResizeObserver(() => {
    if (!el.clientWidth || !el.clientHeight) return
    if (graphChart) graphChart.resize()
    else renderGraph(data)
  })
  graphObserver.observe(el)
  if (!el.clientWidth || !el.clientHeight) return
  const entities = data.entities || []
  const relations = data.relations || []

  // 类型 → 颜色索引：与图例同源（graphTypeColors 基于全量数据生成）。
  // 筛选后若重建 typeIndex，类型顺序会变 → 节点颜色与图例错位（bug 修复 2026-08-25）
  const typeList = Object.keys(graphTypeColors.value)
  const typeIndex = {}
  typeList.forEach((t, i) => { typeIndex[t] = i })
  const colors = typeList.map((t) => graphTypeColors.value[t])

  // 节点：id = 唯一键（source_file::name），label 显示纯名——内部隔离、展示精简。
  // 样式（2026-08-25 终版）：本体按实体类型着色、无文件色外圈；来源文件只在
  // hover tooltip 与点击详情中展示（图面保持干净，不预设任何文件维度视觉）。
  const nodes = entities.map((e) => {
    const key = graphKey(e.source_file, e.name)
    const t = e.entity_type || 'other'
    return {
      id: key,
      name: e.name,
      value: 0,
      category: typeIndex[t] !== undefined ? typeIndex[t] : 0,
      description: e.description || '',
      source_file: e.source_file || null,
      symbolSize: 8,
    }
  })
  const keyToNode = new Map(nodes.map((n) => [n.id, n]))

  // 边端点解析（三级）：精确唯一键 → 老数据关系无 source_file 时按 name 唯一匹配
  // 节点 id → 同名多节点无法确定指向才丢边。degree 与 links 共用同一解析，保证一致。
  function resolveEdgeKey(r, side) {
    const name = side === 's' ? r.source_entity : r.target_entity
    const key = graphKey(r.source_file, name)
    if (keyToNode.has(key)) return key
    const matches = nodes.filter((n) => n.name === name)
    return matches.length === 1 ? matches[0].id : null
  }

  // 计算连接度（按唯一键：同名不同文件的节点各自统计）
  const degree = {}
  const links = []
  for (const r of relations) {
    const sk = resolveEdgeKey(r, 's')
    const tk = resolveEdgeKey(r, 't')
    if (!sk || !tk) continue
    degree[sk] = (degree[sk] || 0) + 1
    degree[tk] = (degree[tk] || 0) + 1
    links.push({ source: sk, target: tk, value: r.relation_type })
  }
  for (const n of nodes) {
    n.value = degree[n.id] || 0
    n.symbolSize = 8 + Math.min(n.value, 12) * 2
  }

  graphChart = graphRenderer.init(el)
  const palette = graphPalette()
  graphChart.setOption({
    backgroundColor: 'transparent',
    tooltip: {
      formatter: (p) => {
        if (p.dataType === 'node') {
          const t = p.data.category !== undefined ? typeList[p.data.category] : 'other'
          const sf = p.data.source_file || ''
          return `${p.data.name} · ${t}${sf ? `<br/>来自：${sf}` : ''}`
        }
        return p.data.value || ''
      },
    },
    series: [{
      type: 'graph',
      layout: 'force',
      force: { repulsion: 400, edgeLength: 120, gravity: 0.1, layoutAnimation: false },
      data: nodes,
      links: links,
      categories: typeList.map((t) => ({ name: t })),
      roam: true,
      draggable: true,
      animation: !window.matchMedia('(prefers-reduced-motion: reduce)').matches,
      color: colors,
      label: { show: true, position: 'right', formatter: '{b}', fontSize: 12, color: palette.label.color },
      lineStyle: { color: palette.lineStyle.color, width: 1.2, curveness: 0.15, opacity: 0.6 },
      edgeLabel: {
        show: true,
        formatter: (p) => p.data.value || '',
        fontSize: 10,
        color: palette.edgeLabel.color,
        position: 'middle',
      },
      // 描边 = 来源文件色（2026-08-25：同名不同文件的实体一眼区分，本体色仍按实体类型）
      itemStyle: {
        shadowBlur: 3,
        shadowColor: 'rgba(0,0,0,0.10)',
        shadowOffsetY: 1,
        borderColor: palette.itemStyle.borderColor,
        borderWidth: 1.5,
      },
      emphasis: {
        focus: 'adjacency',
        lineStyle: { color: palette.emphasis.lineStyle.color, width: 2.5 },
        itemStyle: { shadowBlur: 16, shadowColor: 'rgba(67,72,255,0.5)' },
        label: { fontSize: 12, color: palette.emphasis.label.color },
      },
    }],
  })


  graphChart.on('click', (params) => {
    if (params.dataType === 'node') {
      clearHighlight()
      graphNodeDetail.value = {
        label: params.data.name,
        type: params.data.category !== undefined ? typeList[params.data.category] : 'other',
        description: params.data.description,
        source_file: params.data.source_file || null,
        neighbors: null,
        neighborTotal: 0,
        neighborsLoading: true,
        neighborsError: '',
      }
      loadNeighbors(params.data.name, params.data.source_file || null)
    } else {
      clearHighlight()
      graphNodeDetail.value = null
    }
  })
}

// 高亮的节点索引（点击邻居跳转时切换高亮）
let lastHighlightedIndex = -1

function clearHighlight() {
  if (graphChart && lastHighlightedIndex >= 0) {
    graphChart.dispatchAction({ type: 'downplay', seriesIndex: 0, dataIndex: lastHighlightedIndex })
    lastHighlightedIndex = -1
  }
}

// 加载选中实体的全部邻居（不受图可视化的 top-N 截断影响；
// source_file 给定 → 只查该文件内的同名实体，同名不同文件各自独立）
async function loadNeighbors(name, sourceFile = null) {
  const kbId = activeKb.value?.id
  const detail = graphNodeDetail.value
  if (!kbId || !detail) return
  detail.neighborsLoading = true
  detail.neighborsError = ''
  try {
    const params = { entity: name, limit: 50 }
    if (sourceFile) params.source_file = sourceFile
    const res = await api.get(`/knowledge/bases/${kbId}/graph/neighbors`, params)
    detail.neighbors = res.neighbors || []
    detail.neighborTotal = res.total
  } catch (e) {
    detail.neighborsError = e.response?.data?.detail || '关联关系加载失败'
    detail.neighbors = []
    detail.neighborTotal = 0
  } finally {
    detail.neighborsLoading = false
  }
}

// 点击右侧栏邻居：加载该邻居的详情与它的邻居，并高亮图中的对应节点
function focusNeighbor(n) {
  const kbId = activeKb.value?.id
  if (!kbId) return
  clearHighlight()
  graphNodeDetail.value = {
    label: n.name,
    type: n.entity_type || 'other',
    description: n.description || '',
    source_file: n.source_file || null,
    neighbors: null,
    neighborTotal: 0,
    neighborsLoading: true,
    neighborsError: '',
  }
  void loadNeighbors(n.name, n.source_file || null)
  if (graphChart) {
    const data = graphChart.getOption()?.series?.[0]?.data || []
    const idx = data.findIndex((d) => d && d.id === graphKey(n.source_file, n.name))
    if (idx >= 0) {
      lastHighlightedIndex = idx
      graphChart.dispatchAction({ type: 'highlight', seriesIndex: 0, dataIndex: idx })
    }
  }
}

function leaveGraph() {
  pendingEntity = null
  graphRequest++
  graphLoading.value = false
  disposeGraph()
}
onBeforeUnmount(leaveGraph)

// 切到图谱页时自动加载（点击 tab 或 URL 刷新初始化都会触发）。
// 同时监听 activeKb：URL 初始化时 activeTab 先变、activeKb 后设置，
// 只监听 activeTab 会在 activeKb 还是 null 时触发 loadGraph 而直接返回。
watch([activeTab, () => activeKb.value?.id], ([tab, kbId]) => {
  if (tab === 'graph' && kbId) loadGraph()
  else leaveGraph()
  if (tab === 'benchmarks' && kbId) loadBenchmarkData()
})
const fileList = ref([])
tasks.onRestoredFiles((kbId, files) => {
  if (activeKb.value?.id === kbId) fileList.value = files
})
const filesError = ref('')
const loading = ref(true)
const filesLoading = ref(false)
const catalogError = ref('')
const catalogQuery = ref('')
const listView = useStorage('easyrag.libraryListView', false)

const showCreate = ref(false)
const newKb = reactive({ name: '', description: '' })
const creating = ref(false)
const createError = ref('')

const showEdit = ref(false)
const editForm = reactive({ name: '', description: '' })
const saving = ref(false)
const editError = ref('')

const showUpload = ref(false)
const engineLabel = ref('系统 OCR')
watch(showUpload, async open => {
  if (!open) return
  try {
    const { engine } = await api.get('/settings/engine')
    engineLabel.value = ({ rapidocr: 'RapidOCR', mineru: 'MinerU', official: 'MinerU Official（上传至官方云）', paddlex: 'PP-StructureV3' })[engine] || '系统 OCR'
  } catch { engineLabel.value = '系统 OCR' }
})
const uploadFiles = ref([])        // 待上传文件列表 [{ file, status, progress, message }]，支持一次选择/拖拽多个 + 并行上传
const uploading = ref(false)
const uploadMsg = ref('')
const uploadOk = ref(false)
const uploadPhase = ref('idle')
const indexProgress = ref(0)
const uploadParser = ref(null)
const uploadParserChoice = ref('auto')
const uploadSourceKbName = ref('')
const uploadElapsedSeconds = ref(0)
const uploadProgressIdleSeconds = ref(0)
const uploadConnectionIssue = computed(() => uploadFiles.value.some(item => item.job?.offline))
const dragOver = ref(false)
const enqueueUpload = createUploadQueue(3)
let uploadClockTimer = null
let lastProgressSignature = ''
let lastProgressChangedAt = 0
let knowledgeSelectionRevision = 0
let fileRequestRevision = 0

const previewFile = ref(null)

const showDeleteConfirm = ref(false)
const deleteTarget = ref(null)
const deleteSuccess = ref('')

const showKbDeleteConfirm = ref(false)
const showFilesDeleteConfirm = ref(false)

const retrievalQuery = ref('')
const retrievalTopK = ref(5)
const retrievalThreshold = ref(0.3)
const retrievalMode = ref('basic')
const retrievalAttempted = ref(false)
const retrievalLoading = ref(false)
const retrievalRun = ref(null)
const retrievalError = ref('')
const selectedSubQuestion = ref(-1)  // -1 = 全部，0/1/2... = 对应子问题
let retrievalRequestRevision = 0
const notify = inject(notifyKey)

// 评估基准：指标目录来自 /evaluation/metric-catalog（后端按 RAGAS/LLM 配置
// 裁决 available），开关状态只在「新建基准」时提交，不落库为全局偏好。
const benchList = ref([])
const benchDatasets = ref([])
const benchLoading = ref(false)
const benchRunningId = ref(null)
const showBenchCreate = ref(false)
const benchForm = reactive({ mode: 'basic', name: '', description: '', datasetId: '', topK: 5 })
const benchCreating = ref(false)
const benchFormError = ref('')
const showBenchDeleteConfirm = ref(false)
const benchDeleteTarget = ref(null)
let benchCatalog = []

const BENCH_METRIC_META = [
  { id: 'recall_at_k', name: 'Recall@K', description: '衡量相关内容是否被检索到。', group: '检索质量', icon: ScanSearch, defaults: () => ({ enabled: true, threshold: 0.8 }) },
  { id: 'mrr_at_k', name: 'MRR@K', description: '衡量首个相关结果的排序位置。', group: '排序质量', icon: ListFilter, defaults: () => ({ enabled: true, threshold: 0.7 }) },
  { id: 'context_relevance', name: '上下文相关性', description: '判断召回内容与问题的相关程度。', group: '语义质量', icon: Waypoints, defaults: () => ({ enabled: false, threshold: 0.75 }) },
  { id: 'faithfulness', name: '回答忠实度', description: '检查回答是否由检索到的上下文支撑。', group: '生成质量', icon: CheckCircle2, defaults: () => ({ enabled: false, threshold: 0.9 }) },
]

const benchMetrics = reactive(BENCH_METRIC_META.map((meta) => ({
  ...meta,
  enabled: meta.defaults().enabled,
  available: true,
  unavailableReason: '',
})))

const ACCEPT_EXTS = [
  '.txt', '.md', '.pdf', '.docx', '.pptx', '.xlsx',
  '.png', '.jpg', '.jpeg', '.bmp', '.webp', '.gif', '.tif', '.tiff', '.jp2',
]
const MINERU_EXTS = new Set([
  '.pdf', '.docx', '.pptx', '.xlsx', '.png', '.jpg', '.jpeg',
  '.bmp', '.webp', '.gif', '.tif', '.tiff', '.jp2',
])
const LOCAL_PARSER_EXTS = new Set([
  '.txt', '.md', '.pdf', '.docx', '.png', '.jpg', '.jpeg', '.bmp', '.webp',
])
const parserOptions = [
  { value: 'mineru', label: 'MinerU', description: '版面、表格与公式识别' },
  { value: 'auto', label: '系统默认', description: '按 OCR 设置与文件类型解析' },
  { value: 'local', label: '本地解析', description: '适合纯文本和简单文档' },
]

const coverIndex = computed(() => new Map(kbList.value.map((kb, index) => [kb.id, index])))
const filteredKbs = computed(() => {
  const keyword = catalogQuery.value.trim().toLowerCase()
  if (!keyword) return kbList.value
  return kbList.value.filter((kb) => `${kb.name || ''} ${kb.description || ''}`.toLowerCase().includes(keyword))
})

const recentlyCreatedCount = computed(() => {
  const cutoff = Date.now() - 30 * 24 * 60 * 60 * 1000
  return kbList.value.filter((kb) => {
    const time = Date.parse(kb.created_at)
    return Number.isFinite(time) && time >= cutoff
  }).length
})


const displayProgress = computed(() => {
  if (uploadPhase.value === 'done' || uploadPhase.value === 'failed') return 100
  const total = uploadFiles.value.length
  if (!total) return 0
  // Reserve one fifth for transfer and the rest for parsing and indexing.
  const sum = uploadFiles.value.reduce((progress, item) => {
    if (item.status === 'failed' || item.status === 'done') return progress + 100
    if (item.status === 'indexing') return progress + 20 + 0.8 * item.progress
    return progress + item.progress * 0.2
  }, 0)
  return Math.round(sum / total)
})

const progressLabel = computed(() => {
  const total = uploadFiles.value.length
  const doneN = uploadFiles.value.filter((it) => it.status === 'done' || it.status === 'failed').length
  const prefix = total > 1 ? `（已完成 ${doneN}/${total}）` : ''
  if (uploadPhase.value === 'done') return '处理完成'
  if (uploadPhase.value === 'failed') return '处理失败'
  if (!uploading.value) return ''
  // 并行：以文件列表状态为准（传输中/索引中/等待中），各文件明细见列表
  const active = uploadFiles.value.find((it) => it.status === 'indexing')
  if (active?.message) return `${active.message} ${prefix}`
  if (active) return `正在建立索引 ${prefix}`
  if (uploadFiles.value.some((it) => it.status === 'transferring' || it.status === 'pending')) {
    return `正在上传文件 ${prefix}`
  }
  return `正在处理 ${prefix}`
})

const retrievalContract = computed(() => JSON.stringify({
  method: 'POST',
  endpoint: `/api/v1/knowledge/bases/${activeKb.value?.id || '<knowledge_base_id>'}/retrieval/test`,
  body: {
    query: retrievalQuery.value || '<用户问题>',
    top_k: retrievalTopK.value,
    score_threshold: retrievalThreshold.value,
    mode: retrievalMode.value,
  },
}, null, 2))

const hasRetrievalResult = computed(() => {
  const run = retrievalRun.value
  if (!run) return false
  if (run.mode === 'enhanced') return (run.knowledge_blocks?.length || 0) > 0
  return (run.results?.length || 0) > 0
})

// 按当前选中的子问题过滤知识块（-1 = 全部）
const filteredBlocks = computed(() => {
  const run = retrievalRun.value
  if (!run || run.mode !== 'enhanced') return []
  const blocks = run.knowledge_blocks || []
  if (selectedSubQuestion.value < 0) return blocks
  const subQuestions = run.query_decomposition?.sub_questions || []
  const target = subQuestions[selectedSubQuestion.value]
  if (!target) return blocks
  return blocks.filter((b) => (b.sub_questions || []).includes(target))
})

const graphPreviewNodes = computed(() => {
  const positions = [
    { x: 110, y: 82 }, { x: 340, y: 62 }, { x: 570, y: 82 },
    { x: 105, y: 268 }, { x: 340, y: 292 }, { x: 575, y: 268 },
  ]
  return fileList.value.slice(0, positions.length).map((file, index) => ({
    id: file.id,
    x: positions[index].x,
    y: positions[index].y,
    type: (file.file_type || 'FILE').toUpperCase(),
    label: truncate(file.filename, 10),
  }))
})

function formatNumber(value) {
  return Number(value || 0).toLocaleString('zh-CN')
}

function formatSize(bytes) {
  const value = Number(bytes || 0)
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / 1024 / 1024).toFixed(1)} MB`
}

function formatDate(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value).slice(0, 10)
  return new Intl.DateTimeFormat('zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit' }).format(date)
}

function statusLabel(status) {
  return { completed: '已完成', pending: '等待中', processing: '处理中', failed: '失败' }[status] || status || '未知'
}

function shortId(value) {
  const text = String(value || '')
  return text.length > 12 ? `${text.slice(0, 8)}…` : text || '—'
}

function formatDuration(totalSeconds) {
  const seconds = Math.max(0, Number(totalSeconds || 0))
  if (seconds < 60) return `${seconds}秒`
  const minutes = Math.floor(seconds / 60)
  const remaining = seconds % 60
  return `${minutes}分${String(remaining).padStart(2, '0')}秒`
}

function shortCollectionName(value) {
  const text = String(value || '默认集合')
  return text.length > 22 ? `${text.slice(0, 20)}…` : text
}

function truncate(value, length) {
  const text = String(value || '')
  return text.length > length ? `${text.slice(0, length - 1)}…` : text
}

function formatSimilarity(value) {
  const score = Number(value)
  return Number.isFinite(score) ? score.toFixed(4) : '—'
}

function pageRange(hit) {
  const start = hit?.page_start
  const end = hit?.page_end
  if (start === null || start === undefined) return ''
  if (end === null || end === undefined || Number(end) === Number(start)) return `第 ${start} 页`
  return `第 ${start}–${end} 页`
}

function parserDisplayName(value) {
  return ({ mineru: 'MinerU', rapidocr: 'RapidOCR', official: 'MinerU Official', paddlex: 'PP-StructureV3' })[value] || String(value || '')
}

function openEditKb() {
  editForm.name = activeKb.value?.name || ''
  editForm.description = activeKb.value?.description || ''
  editError.value = ''
  showEdit.value = true
}

async function saveKb() {
  if (saving.value) return
  editError.value = ''
  if (!editForm.name.trim()) {
    editError.value = '请输入知识库名称。'
    return
  }
  saving.value = true
  try {
    const updated = await api.patch(`/knowledge/bases/${activeKb.value.id}`, {
      name: editForm.name.trim(),
      description: editForm.description.trim(),
    })
    // 同步详情页标题与列表页条目
    if (activeKb.value) {
      activeKb.value.name = updated.name
      activeKb.value.description = updated.description
    }
    const idx = kbList.value.findIndex((kb) => kb.id === updated.id)
    if (idx !== -1) kbList.value[idx] = { ...kbList.value[idx], ...updated }
    showEdit.value = false
    notify('知识库信息已更新。')
  } catch (error) {
    editError.value = error.response?.data?.detail || '保存失败，请稍后重试。'
  } finally {
    saving.value = false
  }
}

// ── 评估基准（/evaluation/benchmarks）──────────────────────────────────

async function loadBenchmarkData() {
  if (!activeKb.value) return
  const kbId = activeKb.value.id
  benchLoading.value = true
  try {
    const [benchmarks, datasets, catalog] = await Promise.all([
      api.get(`/evaluation/benchmarks?kb_id=${kbId}`),
      api.get(`/evaluation/datasets?kb_id=${kbId}`),
      api.get('/evaluation/metric-catalog'),
    ])
    if (activeKb.value?.id !== kbId) return
    benchList.value = benchmarks
    benchDatasets.value = datasets
    benchCatalog = Array.isArray(catalog) ? catalog : []
    const byId = new Map(benchCatalog.map((item) => [item.id, item]))
    for (const metric of benchMetrics) {
      const remote = byId.get(metric.id)
      metric.available = remote ? remote.available !== false : true
      metric.unavailableReason = remote?.unavailable_reason || ''
      if (!metric.available) metric.enabled = false
    }
  } catch (error) {
    notify(error.response?.data?.detail || '基准加载失败，请稍后重试。', 'error')
  } finally {
    benchLoading.value = false
  }
}

function openBenchmarkCreate() {
  if (!benchDatasets.value.length) {
    notify('请先在「RAG 评估」页把用例保存为评测集，再创建基准。', 'info')
    selectTab('evaluation')
    return
  }
  benchForm.mode = 'basic'
  benchForm.name = ''
  benchForm.description = ''
  benchForm.datasetId = benchDatasets.value[0].id
  benchForm.topK = 5
  benchFormError.value = ''
  showBenchCreate.value = true
}

function benchMetricsPayload() {
  const metrics = {}
  let enabledCount = 0
  for (const metric of benchMetrics) {
    const rule = { enabled: metric.enabled && metric.available, threshold: metric.defaults().threshold }
    metrics[metric.id] = rule
    if (rule.enabled) enabledCount += 1
  }
  return enabledCount ? metrics : null
}

async function createBenchmark() {
  const name = benchForm.name.trim()
  if (!name || !benchForm.datasetId || benchCreating.value) return
  const metrics = benchMetricsPayload()
  if (!metrics) {
    benchFormError.value = '至少启用一个可用指标。'
    return
  }
  const topK = Math.min(20, Math.max(1, Number(benchForm.topK) || 5))
  benchCreating.value = true
  benchFormError.value = ''
  try {
    const created = await api.post('/evaluation/benchmarks', {
      knowledge_base_id: activeKb.value.id,
      dataset_id: benchForm.datasetId,
      name,
      description: benchForm.description.trim(),
      metrics,
      retrieval_config: { top_k: topK, score_threshold: 0, mode: benchForm.mode },
      status: 'active',
    })
    showBenchCreate.value = false
    benchList.value.unshift(created)
    notify(`基准「${created.name}」已创建。`)
  } catch (error) {
    benchFormError.value = error.response?.data?.detail || '创建失败，请稍后重试。'
  } finally {
    benchCreating.value = false
  }
}

async function runBenchmark(bench) {
  if (benchRunningId.value || bench.status === 'archived') return
  benchRunningId.value = bench.id
  try {
    const runResult = await tasks.evaluate(activeKb.value.id, bench.name, 'benchmarks',
      () => api.post(`/evaluation/benchmarks/${bench.id}/runs`, {}))
    notify(`基准「${bench.name}」运行完成：Recall@K ${Number(runResult.recall_at_k ?? 0).toFixed(3)}，MRR@K ${Number(runResult.mrr_at_k ?? 0).toFixed(3)}。`)
    await loadBenchmarkData()
  } catch (error) {
    const detail = error.response?.data?.detail
    notify(typeof detail === 'string' ? detail : (detail?.message || '基准运行失败，请稍后重试。'), 'error')
  } finally {
    benchRunningId.value = null
  }
}

async function duplicateBenchmark(bench) {
  try {
    const copy = await api.post(`/evaluation/benchmarks/${bench.id}/duplicate`, {})
    benchList.value.unshift(copy)
    notify(`已复制为「${copy.name}」（草稿状态）。`)
  } catch (error) {
    notify(error.response?.data?.detail || '复制失败，请稍后重试。', 'error')
  }
}

function confirmBenchmarkDelete(bench) {
  benchDeleteTarget.value = bench
  showBenchDeleteConfirm.value = true
}

async function doDeleteBenchmark() {
  const target = benchDeleteTarget.value
  if (!target) return
  await api.delete(`/evaluation/benchmarks/${target.id}`)
  benchList.value = benchList.value.filter((item) => item.id !== target.id)
  showBenchDeleteConfirm.value = false
  notify(`基准「${target.name}」已删除。`)
}

function benchStatusLabel(status) {
  return { draft: '草稿', active: '启用', archived: '归档' }[status] || status
}

function benchDatasetName(datasetId) {
  return benchDatasets.value.find((ds) => ds.id === datasetId)?.name || '—'
}

function benchMetricSummary(bench) {
  const metrics = bench.metrics || {}
  const catalogNames = new Map(benchCatalog.map((item) => [item.id, item.name]))
  return BENCH_METRIC_META
    .filter((meta) => metrics[meta.id]?.enabled)
    .map((meta) => catalogNames.get(meta.id) || meta.name)
    .join('、') || '—'
}

async function loadKbs() {
  loading.value = true
  catalogError.value = ''
  try {
    kbList.value = await api.get('/knowledge/bases')
  } catch (error) {
    catalogError.value = error.response?.data?.detail || '无法连接知识库服务，请稍后重试。'
  } finally {
    loading.value = false
  }
}

async function loadFiles(kbId = activeKb.value?.id, selectionRevision = knowledgeSelectionRevision) {
  if (!kbId) return
  const requestRevision = ++fileRequestRevision
  filesLoading.value = true
  filesError.value = ''
  try {
    const files = await api.get(`/knowledge/bases/${kbId}/files`)
    if (
      requestRevision === fileRequestRevision
      && selectionRevision === knowledgeSelectionRevision
      && String(activeKb.value?.id || '') === String(kbId)
    ) {
      fileList.value = files
    }
  } catch (error) {
    if (
      requestRevision === fileRequestRevision
      && selectionRevision === knowledgeSelectionRevision
      && String(activeKb.value?.id || '') === String(kbId)
    ) {
      fileList.value = []
      filesError.value = error.response?.data?.detail || '文件列表加载失败。'
    }
  } finally {
    if (requestRevision === fileRequestRevision) filesLoading.value = false
  }
}

async function createKb() {
  if (creating.value) return
  createError.value = ''
  if (!newKb.name.trim()) {
    createError.value = '请输入知识库名称。'
    return
  }
  creating.value = true
  try {
    const created = await api.post('/knowledge/bases', { name: newKb.name.trim(), description: newKb.description.trim() })
    showCreate.value = false
    newKb.name = ''
    newKb.description = ''
    await loadKbs()
    const target = kbList.value.find((kb) => kb.id === created?.id) || created
    if (target?.id) await selectKb(target)
  } catch (error) {
    createError.value = error.response?.data?.detail || '创建失败，请稍后重试。'
  } finally {
    creating.value = false
  }
}

async function selectKb(kb, syncRoute = true) {
  const selectionRevision = ++knowledgeSelectionRevision
  resetRetrievalState()
  entityIndex.value = []
  graphData.value = null
  graphNodeDetail.value = null
  activeKb.value = kb
  deleteSuccess.value = ''
  fileList.value = []
  activeTab.value = validTabs.has(String(route.query.tab)) ? String(route.query.tab) : 'files'
  if (syncRoute) {
    await router.replace({ query: { ...route.query, kb: kb.id, tab: activeTab.value, file: undefined } })
  }
  if (selectionRevision !== knowledgeSelectionRevision) return
  await loadFiles(kb.id, selectionRevision)
}

async function leaveKb() {
  knowledgeSelectionRevision += 1
  fileRequestRevision += 1
  resetRetrievalState()
  activeKb.value = null
  activeTab.value = 'files'
  fileList.value = []
  await router.replace({ query: { ...route.query, kb: undefined, tab: undefined, file: undefined } })
}

async function selectTab(tabId) {
  if (!validTabs.has(tabId)) return
  activeTab.value = tabId
  await router.replace({ query: { ...route.query, kb: activeKb.value?.id, tab: tabId, file: undefined } })
}

async function copyKbId() {
  const value = String(activeKb.value?.id || '')
  if (!value) return
  try {
    await navigator.clipboard.writeText(value)
  } catch {
    const textarea = document.createElement('textarea')
    textarea.value = value
    textarea.style.position = 'fixed'
    textarea.style.opacity = '0'
    document.body.appendChild(textarea)
    textarea.select()
    document.execCommand('copy')
    textarea.remove()
  }
  notify('知识库 ID 已复制。')
}

function resetRetrievalState() {
  retrievalScroll = 0
  retrievalRequestRevision += 1
  retrievalLoading.value = false
  retrievalAttempted.value = false
  retrievalRun.value = null
  retrievalError.value = ''
  selectedSubQuestion.value = -1
}

async function runRetrievalPreview() {
  const query = retrievalQuery.value.trim()
  const kbId = String(activeKb.value?.id || '')
  if (!query) {
    notify('请先输入一个用于检索测试的问题。', 'info')
    return
  }
  if (!kbId) {
    notify('请先选择一个知识库。', 'info')
    return
  }

  const requestRevision = ++retrievalRequestRevision
  retrievalAttempted.value = true
  retrievalLoading.value = true
  retrievalRun.value = null
  retrievalError.value = ''

  try {
    const response = await api.post(`/knowledge/bases/${kbId}/retrieval/test`, {
      query,
      top_k: retrievalTopK.value,
      score_threshold: retrievalThreshold.value,
      mode: retrievalMode.value,
    })
    if (
      requestRevision === retrievalRequestRevision
      && String(activeKb.value?.id || '') === kbId
    ) {
      retrievalRun.value = response
      if (response.total) void loadEntities()
    }
  } catch (error) {
    if (
      requestRevision === retrievalRequestRevision
      && String(activeKb.value?.id || '') === kbId
    ) {
      retrievalError.value = error.response?.data?.detail || '检索服务暂时不可用，请稍后重试。'
    }
  } finally {
    if (requestRevision === retrievalRequestRevision) retrievalLoading.value = false
  }
}

function fileExtension(file) {
  if (!file?.name || !file.name.includes('.')) return ''
  return `.${file.name.split('.').pop().toLowerCase()}`
}

function parserOptionAvailable(parser) {
  // 多文件：所选解析器必须对「全部」待传文件可用（否则选项禁用）
  const items = uploadFiles.value
  if (!items.length) return true
  return items.every((it) => {
    const extension = fileExtension(it.file)
    if (parser === 'mineru') return MINERU_EXTS.has(extension)
    if (parser === 'local') return LOCAL_PARSER_EXTS.has(extension)
    return ACCEPT_EXTS.includes(extension)
  })
}

function setUploadFiles(files) {
  // 追加模式：新选择/拖拽的文件追加到现有列表（分批拖入累计），
  // 同名文件替换旧项（避免重复）；上传中不接受新文件（onDrop/onFileSelect 已拦截）
  const valid = []
  const rejected = []
  for (const file of files) {
    const extension = fileExtension(file)
    if (extension && ACCEPT_EXTS.includes(extension)) {
      valid.push({ file, status: 'pending', progress: 0, message: '' })
    } else {
      rejected.push(file.name || '(无扩展名)')
    }
  }
  for (const item of valid) {
    const existingIndex = uploadFiles.value.findIndex((it) => it.file.name === item.file.name)
    if (existingIndex >= 0) {
      uploadFiles.value[existingIndex] = item  // 同名替换（保持列表位置）
    } else {
      uploadFiles.value.push(item)
    }
  }
  if (rejected.length) {
    uploadMsg.value = `已忽略不支持的文件：${rejected.join('、')}`
    uploadOk.value = false
  }
  if (valid.length) {
    uploadMsg.value = ''
    uploadOk.value = false
    // 解析器回退：所选解析器对全部文件不可用则自动切换到适用的
    if (!parserOptionAvailable(uploadParserChoice.value)) {
      uploadParserChoice.value = uploadFiles.value.every((it) => LOCAL_PARSER_EXTS.has(fileExtension(it.file))) ? 'local' : 'mineru'
    }
  }
}

function removeUploadFile(index) {
  uploadFiles.value.splice(index, 1)
  if (!uploadFiles.value.length) uploadMsg.value = ''
}

// 文件行状态标签（并行上传：每个文件独立进度）
function uploadFileStatusLabel(item) {
  switch (item.status) {
    case 'pending': return '等待中'
    case 'transferring': return `传输中 ${item.progress}%`
    case 'indexing': return item.message || '索引中…'
    case 'done': return '索引完成'
    case 'failed': return item.message || '失败'
    default: return ''
  }
}

function onFileSelect(event) {
  const files = Array.from(event.target.files || [])
  // 清空 input value：允许连续选择同一批文件
  event.target.value = ''
  setUploadFiles(files)
}

function onDragOver(event) {
  if (uploading.value) return
  dragOver.value = true
  event.dataTransfer.dropEffect = 'copy'
}

function onDragLeave() {
  dragOver.value = false
}

function onDrop(event) {
  dragOver.value = false
  if (uploading.value) return
  const files = Array.from(event.dataTransfer?.files || [])
  if (!files.length) return
  setUploadFiles(files)
}

function closeUpload() {
  showUpload.value = false
  dragOver.value = false
  // The task center owns in-flight transfers once this dialog is closed.
  stopUploadClock()
  uploading.value = false
  uploadFiles.value = []
  uploadMsg.value = ''
  uploadPhase.value = 'idle'
  indexProgress.value = 0
  uploadParser.value = null
  uploadParserChoice.value = 'auto'
}

function startUploadClock() {
  if (uploadClockTimer) clearInterval(uploadClockTimer)
  uploadElapsedSeconds.value = 0
  uploadProgressIdleSeconds.value = 0
  lastProgressChangedAt = Date.now()
  uploadClockTimer = setInterval(() => {
    uploadElapsedSeconds.value += 1
    uploadProgressIdleSeconds.value = Math.floor((Date.now() - lastProgressChangedAt) / 1000)
  }, 1000)
}

function stopUploadClock() {
  if (uploadClockTimer) {
    clearInterval(uploadClockTimer)
    uploadClockTimer = null
  }
}

async function doUpload() {
  if (!uploadFiles.value.length || !activeKb.value) return
  const kbId = activeKb.value.id
  uploadSourceKbName.value = activeKb.value.name || '原知识库'
  const items = uploadFiles.value
  uploading.value = true
  uploadMsg.value = ''
  uploadOk.value = false
  startUploadClock()
  uploadPhase.value = 'transferring'
  const parser = uploadParserChoice.value
  const results = await Promise.all(items.map(it => transfer(kbId, it, parser)))
  if (items !== uploadFiles.value) {
    if (!disposed) notify(results.every(r => r.ok) ? '文档已完成索引。' : '部分文件未完成，请在任务中心查看。',
      results.every(r => r.ok) ? 'success' : 'error')
    return
  }
  stopUploadClock()
  uploading.value = false
  const okN = results.filter((r) => r.ok).length
  const total = results.length
  uploadPhase.value = okN > 0 ? 'done' : 'failed'
  if (okN === total) {
    uploadMsg.value = `全部 ${total} 个文件上传并索引完成。`
    uploadOk.value = true
    uploadFiles.value = []
  } else {
    const failed = results.filter((r) => !r.ok)
    uploadMsg.value = `${okN}/${total} 个文件成功；失败：${failed.map((r) => r.name).join('、')}（原因见文件列表）`
    uploadOk.value = okN > 0
    // 失败的留在列表供重试；成功的从列表移除
    uploadFiles.value = uploadFiles.value.filter((it) => it.status !== 'done')
  }
  if (okN > 0) notify(`「${uploadSourceKbName.value}」中 ${okN} 个文件索引完成。`)
}

async function transfer(kbId, item, parser, previous) {
  const job = previous || tasks.start('file', item.file.name, { kb: kbId, tab: 'files' }, '等待上传')
  Object.assign(job, { state: 'running', progress: null, message: '等待上传', remoteId: null })
  item.job = job
  item.status = 'pending'
  item.progress = 0
  item.message = ''
  try {
    const result = await enqueueUpload(() => {
      if (disposed) throw new Error('已离开工作区')
      item.status = 'transferring'
      job.message = '正在上传'
      const body = new FormData()
      body.append('file', item.file)
      body.append('parser', parser)
      return api.upload('/knowledge/bases/' + kbId + '/upload', body, event => {
        if (event.total) job.progress = item.progress = Math.round(100 * event.loaded / event.total)
      })
    })
    if (uploadFiles.value.includes(item)) uploadPhase.value = 'indexing'
    item.status = 'indexing'
    item.progress = 0
    job.progress = null
    job.message = '等待解析'
    job.retry = () => reindexFile({ id: result.file_id, filename: job.title }, kbId, job)
    await pollIndexing(kbId, result.file_id, job, item)
  } catch (error) {
    tasks.finish(job, 'failed', uploadErrorMessage(error))
    job.retry = () => transfer(kbId, item, parser, job)
  }
  item.status = job.state === 'done' ? 'done' : 'failed'
  item.message = job.message
  return { name: job.title, ok: job.state === 'done' }
}

let disposed = false
function pollIndexing(kbId, fileId, job, item) {
  return tasks.follow(job, fileId, (files, target) => {
    if (String(activeKb.value?.id || '') === String(kbId)) {
      fileList.value = files
    }
    if (item) {
      item.message = target.progress_message || ''
      item.progress = target.progress ?? 0
      if (uploadFiles.value.includes(item)) {
        uploadParser.value = target
        indexProgress.value = item.progress
        const signature = uploadFiles.value.map(it => [it.progress, it.message].join(':')).join('|')
        if (signature !== lastProgressSignature) lastProgressChangedAt = Date.now()
        lastProgressSignature = signature
      }
    }
  })
}

function closePreview() {
  previewFile.value = null
  if (route.path === '/knowledge' && route.query.file) router.replace({ query: { ...route.query, file: undefined } })
}
function openPreview(file) {
  if (file.status === 'completed') previewFile.value = { ...file, kbId: activeKb.value.id }
}

function confirmDelete(file) {
  deleteTarget.value = file
  showDeleteConfirm.value = true
}

async function doDelete() {
  if (!deleteTarget.value || !activeKb.value) return
  deleteSuccess.value = ''
  const filename = deleteTarget.value.filename
  await api.delete(`/knowledge/bases/${activeKb.value.id}/files/${deleteTarget.value.id}`)
  showDeleteConfirm.value = false
  deleteTarget.value = null
  deleteSuccess.value = `「${filename}」已删除。`
  await loadFiles()
  setTimeout(() => { deleteSuccess.value = '' }, 3000)
}

function confirmDeleteKb() {
  if (!activeKb.value) return
  showKbDeleteConfirm.value = true
}

async function doDeleteKb() {
  if (!activeKb.value) return
  const kbId = activeKb.value.id
  const res = await api.delete(`/knowledge/bases/${kbId}`)
  showKbDeleteConfirm.value = false
  await leaveKb()
  await loadKbs()
  notify(`知识库已删除（${res?.deleted_files ?? 0} 个文件）。`)
}

function confirmDeleteAllFiles() {
  if (!activeKb.value || !fileList.value.length) return
  showFilesDeleteConfirm.value = true
}

async function doDeleteAllFiles() {
  if (!activeKb.value) return
  const kbId = activeKb.value.id
  const selectionRevision = knowledgeSelectionRevision
  const res = await api.delete(`/knowledge/bases/${kbId}/files`)
  showFilesDeleteConfirm.value = false
  deleteSuccess.value = `已删除 ${res?.deleted_files ?? 0} 个文件。`
  await loadFiles(kbId, selectionRevision)
  setTimeout(() => { deleteSuccess.value = '' }, 3000)
}

const reindexingIds = ref([])

async function reindexFile(file, kbId = activeKb.value?.id, previous) {
  if (!kbId || reindexingIds.value.includes(file.id)) return
  reindexingIds.value.push(file.id)
  const job = previous || tasks.start('file', file.filename, { kb: kbId, tab: 'files' }, '重新索引中')
  Object.assign(job, { state: 'running', message: '重新索引中', remoteId: null })
  job.retry = () => reindexFile(file, kbId, job)
  try {
    await api.post('/knowledge/bases/' + kbId + '/files/' + file.id + '/reindex')
    await pollIndexing(kbId, file.id, job)
    if (job.state === 'done') notify('「' + file.filename + '」重新索引完成。')
    else notify(job.message, 'error')
  } catch (error) {
    const detail = error.response?.data?.detail
    tasks.finish(job, 'failed', typeof detail === 'string' ? detail : '重新索引失败，请稍后重试。')
    if (error.response?.status === 409) delete job.retry
    notify(job.message, 'error')
  } finally {
    reindexingIds.value = reindexingIds.value.filter(id => id !== file.id)
  }
}

async function applyRouteQuery() {
  const kbId = typeof route.query.kb === 'string' ? route.query.kb : ''
  const tab = typeof route.query.tab === 'string' && validTabs.has(route.query.tab) ? route.query.tab : 'files'
  const fileId = typeof route.query.file === 'string' ? route.query.file : ''
  if (!kbId) return
  if (!kbList.value.some(item => item.id === kbId)) await loadKbs()
  if (route.query.kb !== kbId) return
  const kb = kbList.value.find((item) => String(item.id) === kbId)
  if (!kb) return
  activeTab.value = tab
  if (activeKb.value?.id !== kb.id) await selectKb(kb, false)
  if (fileId && route.query.file === fileId && activeKb.value?.id === kbId) {
    if (!fileList.value.some(item => item.id === fileId && item.status === 'completed')) await loadFiles()
    if (route.query.file !== fileId || activeKb.value?.id !== kbId) return
    const file = fileList.value.find((item) => String(item.id) === fileId)
    if (file?.status === 'completed') openPreview(file)
    else {
      notify('文件不可用或仍在处理中，请查看文件列表。', 'info')
      closePreview()
    }
  }
}

onMounted(async () => {
  await loadKbs()
  await applyRouteQuery()
})

watch(() => [route.query.kb, route.query.tab, route.query.file], () => {
  if (route.path === '/knowledge') applyRouteQuery()
})

onBeforeUnmount(() => {
  disposed = true
  stopUploadClock()
})
</script>

<style scoped src="../styles/knowledge-workspace.css"></style>

<style scoped>
.entity-evidence { display:grid; gap:7px; margin-top:10px; overflow-wrap:anywhere; }
.entity-evidence small { color:var(--gray-500); font-size:11px; }
.entity-snippet { background:var(--surface); color:var(--gray-700); border:1px solid var(--border); text-align:left; border-radius:6px; padding:6px; font-size:12px; line-height:1.6; display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; }
.entity-snippet:hover { border-color:var(--accent); }
.entity-evidence .hit-actions { margin-top:0; gap:4px; }
.hit-actions { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
.hit-actions button { display: inline-flex; gap: 5px; align-items: center; padding: 5px 9px; color: var(--accent); background: var(--accent-soft); border: 0; border-radius: 7px; font-size: 12px; }
.hit-actions button:hover { background: var(--accent); color: var(--surface); }
</style>
