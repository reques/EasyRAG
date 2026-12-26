<template>
  <div class="chat-view" :class="{ 'has-task-panel': (panelOpen || sourcePreview) && !narrowScreen }">
    <!-- 消息区 -->
    <div class="chat-main" @dragover="onFileDrag" @dragleave="onFileLeave" @drop="onFileDrop" :class="{ 'is-home': isHome }">
      <Transition name="drop">
        <div v-if="isOverDropZone" class="chat-drop" role="status">
          <ImagePlus :size="32" />
          <strong>{{ canAttach ? '松开以添加图片' : '当前无法添加图片' }}</strong>
          <span v-if="canAttach">一次一张，最大 8 MB</span>
        </div>
      </Transition>
      <div class="session-toolbar">
        <label class="session-agent-picker"><Bot :size="15" /><select v-model="selectedAgentId" aria-label="选择智能体" :disabled="sending || historyLoading" @change="changeAgent"><option value="">自动选择智能体</option><optgroup label="主智能体"><option v-for="agent in agentOptions.filter(a => a.kind === 'main')" :key="agent.id" :value="agent.id" :disabled="!agent.enabled">{{ agent.name }}{{ agent.enabled ? '' : '（已停用）' }}</option></optgroup><optgroup label="试用子智能体"><option v-for="agent in agentOptions.filter(a => a.kind === 'subagent')" :key="agent.id" :value="agent.id" :disabled="!agent.enabled">{{ agent.name }}{{ agent.enabled ? '' : '（已停用）' }}</option></optgroup><option v-if="selectedAgentId && !selectedAgent" :value="selectedAgentId" disabled>智能体已移除</option></select><router-link to="/agents" title="管理智能体" aria-label="管理智能体"><Settings2 :size="14" /></router-link></label>
        <span v-if="agentLoadError" class="session-agent-error" role="alert">{{ agentLoadError }}</span>
        <span v-if="chatStore.activeConversation?.archived_at" class="archived-session-notice">此会话已归档 <button type="button" @click="chatStore.restoreConversation(chatStore.activeConversationId)">恢复会话</button></span>
        <button ref="statusToggleEl" type="button" class="session-status-toggle" :class="{ active: panelOpen }" :aria-expanded="panelOpen" aria-controls="session-status-panel" @click="toggleStatusPanel">
          <ListChecks :size="16" /> <span>状态</span>
          <span v-if="sending" class="session-running-dot" aria-label="正在运行"></span>
        </button>
        <TaskTrigger v-if="isHome && taskCenter" class="home-theme" />
        <ThemeSwitch v-if="isHome" class="home-theme" />
      </div>
    <!-- 消息列表 -->
    <div class="chat-messages" ref="msgContainer" @scroll.passive="onScroll" :class="{ 'is-empty': isHome }">
      <div class="chat-column" ref="messageColumn">
        <div v-if="historyLoading && !messages.length" class="chat-loading" role="status"><LoaderCircle class="spin" :size="18" /> 正在加载会话…</div>
        <div v-else-if="isHome" class="home-intro">
          <span class="home-symbol"><Layers3 :size="24" /></span>
          <h1>今天想了解什么？</h1>
        </div>

        <template v-for="(msg, i) in messages" :key="msg.uid">
          <!-- /compact 结果卡片：上下文已压缩，后续轮次用摘要替代这段历史 -->
          <div v-if="msg && msg.role === 'compact'" class="context-compact-row">
            <div class="context-compact-card">
              <div class="context-compact-head">
                <Minimize2 :size="14" />
                <strong>上下文已压缩</strong>
                <span class="context-compact-stats">
                  折叠 {{ msg.stats?.newlyFolded }} 条 ·
                  保留最近 {{ msg.stats?.kept }} 条 ·
                  约 {{ msg.stats?.tokensBefore }} → {{ msg.stats?.tokensAfter }} tokens
                </span>                <button
                  type="button"
                  class="context-compact-toggle"
                  @click="msg.expanded = !msg.expanded"
                >{{ msg.expanded ? '收起摘要' : '查看摘要' }}</button>
              </div>
              <p v-if="!msg.stats?.complete" class="context-compact-note">
                历史更长时再执行一次 <code>/compact</code> 可继续压缩。
              </p>
              <pre v-if="msg.expanded" class="context-compact-body">{{ msg.content }}</pre>
            </div>
          </div>
          <div
            v-else-if="isVisibleMessage(msg, i)"
            :class="['message', msg.role, { 'msg-enter': msg.enter }]"
          >
          <!-- 用户消息时间: 显示在气泡外上方, 左对齐时间标签, 不放进气泡里 -->
          <div v-if="msg.role === 'user' && msg.time && shouldShowTimeSeparator(i)" class="message-time-separator">{{ msg.time }}</div>
          <div class="message-body">
            <!-- AI 消息时间分隔条: 首条消息 / 距上一条超过 10 分钟时, 居中显示在消息上方 -->
            <div v-if="msg.role === 'assistant' && msg.time && shouldShowTimeSeparator(i)" class="message-time-separator">{{ msg.time }}</div>
            <!-- 操作流（Cursor/Copilot 风格：图标+英文动词+对象），绑定在该条消息上，
                 渲染在答案上方，按实际走的节点（意图/检索/工具/推理/生成）实时流转，
                 不被下一轮覆盖 -->
            <AgentTrace
              v-if="msg.meta?.traceId || (msg.traceEvents && msg.traceEvents.length) || (canObserve && msg.meta?.streamId)"
              :events="msg.traceEvents"
              :sources="msg.sources"
              :elapsed="msg.stepsLoading ? Math.max(0, (statusNow - runStartedAt) / 1000) : msg.meta?.elapsed"
              :running="msg.stepsLoading"
              :reading="!following"
              @inspect="inspectStep"
              :error="msg.error || ''"
              :stopped="!!msg.stopped"
              :stream-id="msg.meta?.streamId || ''"
              :can-observe="canObserve"
              :trace-id="msg.meta?.traceId || ''"
            />
            <WorkProgress
              v-else-if="(msg.workItems && msg.workItems.length) || (msg.progressSummaries && msg.progressSummaries.length)"
              :items="msg.workItems || []"
              :summaries="msg.progressSummaries"
              :running="msg.stepsLoading"
              :reading="!following"
              @inspect="inspectStep"
              :error="msg.error || ''"
              :stopped="!!msg.stopped"
            />
            <div v-if="msg.role === 'user' && (msg.skills?.length || msg.deepResearch)" class="message-skill-strip">
              <span v-if="msg.deepResearch" class="deep-research-chip">
                <Sparkles :size="11" /> 深度研究
              </span>
              <span v-for="skill in msg.skills" :key="skill.id" class="message-skill-chip">
                <WandSparkles :size="11" /> {{ skill.name }}
              </span>
            </div>
            <!-- 主动取消只停止执行，保留提问与已记录的执行事件。 -->
            <div v-if="msg.stopped" class="message-stopped-note">
              <Square :size="11" /> 已停止生成 · 提问与执行记录已保留
            </div>
            <MessageContent :text="msg.content" :sources="msg.sources"
              @preview="openSource" @sources="showAnswerSources(msg.uid)" />
            <button
              v-if="msg.role === 'assistant' && msg.recoverable && i === messages.length - 1 && conversationId && !sending"
              type="button"
              class="resume-work-button"
              @click="send({ resume: true })"
            >
              <RotateCcw :size="13" /> 从断点恢复
            </button>
            <div v-if="msg.role === 'user' && msg.image" class="message-image">
              <img :src="msg.image" alt="用户上传图片" />
            </div>
          </div>
          <div v-if="msg.content" class="message-actions">
            <button
              v-if="msg.role === 'assistant' && msg.sources?.length"
              class="message-copy-btn source-jump" type="button"
              aria-controls="session-status-panel"
              :aria-label="`查看本条回答的 ${msg.sources.length} 条参考来源`"
              title="在状态栏查看来源" @click="showAnswerSources(msg.uid)"
            >
              <BookOpen :size="13" /> {{ msg.sources.length }}
            </button>
            <button v-if="msg.role === 'assistant' && conversationId && msg.content && !msg.streaming && !msg.stepsLoading && !msg.error && !msg.stopped"
              type="button" class="message-copy-btn save-fact" title="保存到记忆" @click="prepareFact(msg)">
              <BookmarkPlus :size="13" /> 记忆
            </button>
            <MessageFeedback v-if="msg.role === 'assistant' && msg.messageId && !msg.streaming" :message-id="msg.messageId" />
            <button
              type="button"
              class="message-copy-btn"
              :title="copiedMessageIndex === i ? '已复制' : '复制文本'"
              @click="copyMessage(msg.content, i)"
            >
              <CheckCircle2 v-if="copiedMessageIndex === i" :size="13" />
              <Copy v-else :size="13" />
              {{ copiedMessageIndex === i ? '已复制' : '复制' }}
            </button>
          </div>
          </div>
        </template>

        <div v-if="sending && connectionState" class="checkpoint-recovery-card" role="status">
          <RotateCcw :size="16" /><span>{{ connectionState }}</span>
        </div>
        <div v-if="hasVisibleUnfinishedTurn" class="checkpoint-recovery-card">
          <RotateCcw :size="16" />
          <span>检测到上次未完成的任务</span>
          <button type="button" @click="send({ resume: true })">从断点恢复</button>
        </div>

        <!-- 思考中占位：还没有任何状态步骤时的等待气泡（有步骤后由消息内面板接管） -->
        <div v-if="sending && statusSteps.length === 0 && !lastAssistantHasContent && !lastAssistantHasProgress" class="message assistant">
          <div class="message-body">
            <div class="message-text typing">思考中<span>.</span><span>.</span><span>.</span></div>
          </div>
        </div>
      </div>
    </div>

    <!-- 输入区：空状态时位于快捷入口上方，有消息后固定底部 -->
    <div class="chat-input" :class="{ 'chat-input--center': isHome }">
      <Transition name="latest">
        <button v-if="!following && messages.length" type="button" class="jump-latest" @click="jumpToLatest">
          <ArrowDown :size="15" /> 回到最新消息
        </button>
      </Transition>
      <div ref="composer" class="chat-input-inner">
        <TransitionGroup name="skill-chip" tag="div" class="selected-skill-row">
          <span v-for="skill in selectedSkills" :key="skill.id" class="selected-skill-chip">
            <WandSparkles :size="12" />
            {{ skill.name }}
            <button type="button" :title="`移除 ${skill.name}`" @click="removeSkill(skill.id)">
              <X :size="12" />
            </button>
          </span>
        </TransitionGroup>
        <!-- 待发送图片预览 -->
        <div v-if="attachedImage" class="image-attach-preview">
          <img :src="attachedImage" alt="待发送图片" />
          <button type="button" class="image-attach-remove" aria-label="移除图片" title="移除图片" @click="removeImage">
            <X :size="14" />
          </button>
        </div>
        <div v-if="imageError" class="image-attach-error" role="alert">{{ imageError }}</div>
        <div v-if="compactError" class="image-attach-error">{{ compactError }}</div>
        <div v-if="showCompactHint" class="compact-hint-row">
          <Minimize2 :size="12" />
          <span>
            可压缩 <strong>{{ contextState.compactable }}</strong> 条历史（更早部分已由自动摘要折叠）：
            输入 <code>/compact</code> 或点右侧按钮。
          </span>
          <button type="button" class="compact-hint-run" :disabled="compacting" @click="runCompact()">
            {{ compacting ? '压缩中…' : '立即压缩' }}
          </button>
        </div>
        <div v-else-if="compacting" class="compact-hint-row">
          <LoaderCircle :size="12" class="spin" />
          <span>正在压缩上下文窗口…</span>
        </div>
        <ComposerPicker ref="picker" :skills="skillOptions" @choose="chooseContext" />
        <textarea
          v-model="input"
          @keydown="onComposerKey"
          @blur="picker?.close()"
          @click="picker?.close()"
          @compositionend="updatePicker"
          @paste="onPaste"
          placeholder="输入问题，@ 引用资料或记忆，/ 选择技能"
          aria-label="消息内容"
          rows="1"
          ref="inputEl"
          @input="autoResize(); updatePicker($event)"
        ></textarea>
        <input
          ref="fileInput"
          type="file"
          accept="image/*"
          class="hidden-file-input"
          @change="onFilePicked"
        />
        <div class="chat-input-actions">
          <div class="composer-control-group">
            <KnowledgeScope v-model="knowledgeScope" :disabled="sending || historyLoading" />
            <button
              type="button"
              class="image-attach-btn"
              aria-label="添加图片"
              :class="{ active: attachedImage }"
              :disabled="!canAttach"
              @click="fileInput?.click()"
              :title="attachedImage ? '已添加图片，点击可替换' : '粘贴或上传图片（模型支持时直接理解，否则自动 OCR 识别文字）'"
            >
              <Plus :size="20" />
            </button>
          <div ref="skillPickerEl" class="skill-picker-shell">
            <button
              type="button"
              class="skill-picker"
              :class="{ open: skillMenuOpen, active: selectedSkills.length }"
              :disabled="sending || skillsLoading"
              aria-label="选择技能"
              :aria-expanded="skillMenuOpen"
              @click="toggleSkillMenu"
            >
              <WandSparkles :size="14" />
              <span>{{ skillsLoading ? '加载技能…' : '技能' }}</span>
              <span v-if="selectedSkills.length" class="skill-picker-count">{{ selectedSkills.length }}</span>
              <ChevronDown :size="13" />
            </button>
            <div v-if="skillMenuOpen" class="skill-dropdown">
              <div class="skill-dropdown-head">
                <div>
                  <strong>选择本次对话可用的 Skill</strong>
                  <small>最多 {{ maxSelectedSkills }} 个；模型按需展开其指令</small>
                </div>
                <button type="button" title="管理 Skill" @click="openSkillConfigModal">
                  <Settings2 :size="15" />
                </button>
              </div>
              <label class="skill-search">
                <Search :size="13" />
                <input v-model="skillSearch" type="search" placeholder="搜索 Skill" />
              </label>
              <div v-if="skillLoadError" class="skill-inline-error">{{ skillLoadError }}</div>
              <div v-else class="skill-dropdown-list">
                <button
                  v-for="skill in filteredSkills"
                  :key="skill.id"
                  type="button"
                  class="skill-dropdown-item"
                  :class="{ selected: selectedSkillIds.includes(skill.id) }"
                  @click="toggleSkill(skill)"
                >
                  <span class="skill-item-icon"><WandSparkles :size="14" /></span>
                  <span class="skill-item-copy">
                    <strong>{{ skill.name }}</strong>
                    <small>{{ skill.description }}</small>
                    <em v-if="skill.tool_names?.length">{{ skill.tool_names.join(' · ') }}</em>
                  </span>
                  <CheckCircle2 v-if="selectedSkillIds.includes(skill.id)" :size="15" />
                  <span v-else class="skill-empty-check"></span>
                </button>
                <div v-if="!filteredSkills.length" class="skill-empty-state">没有匹配的 Skill</div>
              </div>
              <button type="button" class="skill-manage-entry" @click="openSkillConfigModal">
                <Settings2 :size="14" /> 配置与添加 Skill
              </button>
            </div>
          </div>
            <button
              type="button"
              class="deep-research-toggle"
              :class="{ active: deepResearch }"
              :aria-pressed="deepResearch"
              :disabled="sending"
              @click="toggleDeepResearch"
              :title="deepResearch ? '关闭深度研究（恢复自动模式）' : '开启深度研究：由主 Agent 调度研究子智能体，多步检索与推理，回答更深入'"
            >
              <Sparkles :size="13" :class="{ 'is-on': deepResearch }" />
              <span>深度研究</span>
            </button>
            <div ref="ctxRingEl" class="ctx-ring-shell">
              <button
                type="button"
                class="ctx-ring-btn"
                :class="{ open: ctxRingOpen }"
                :disabled="!contextPct && !ctxRingOpen"
                :title="contextRingTitle"
                aria-label="上下文占用情况"
                :aria-expanded="ctxRingOpen"
                @click="ctxRingOpen = !ctxRingOpen"
              >
                <svg viewBox="0 0 20 20" width="16" height="16" class="ctx-ring-svg" aria-hidden="true">
                  <circle class="ctx-ring-track" cx="10" cy="10" r="8" />
                  <circle
                    class="ctx-ring-fill"
                    :class="contextTone"
                    cx="10" cy="10" r="8"
                    :stroke-dasharray="contextRingDash"
                    transform="rotate(-90 10 10)"
                  />
                </svg>
                <span class="ctx-ring-label" :class="contextTone">
                  {{ contextPct === null ? '—' : Math.round(contextPct) + '%' }}
                </span>
              </button>
              <div v-if="ctxRingOpen" class="ctx-ring-pop">
                <div class="ctx-ring-pop-head">
                  <strong>最近一次调用 · 输入占用</strong>
                  <span v-if="lastCallUsage">{{ fmtTokens(contextUsed) }} / {{ contextWindow ? fmtTokens(contextWindow) : '窗口未知' }}<template v-if="contextPct !== null">（{{ contextPct.toFixed(1) }}%）</template></span>
                  <span v-else>暂无单次调用数据</span>
                </div>
                <div v-if="lastCallUsage" class="ctx-ring-bar">
                  <i class="is-input" :style="{ width: contextInputPct + '%' }" :title="'模型输入 ' + fmtK(contextUsed) + ' tokens'"></i>
                  <i class="is-output" :style="{ width: contextOutputPct + '%' }" :title="'本次模型输出 ' + fmtK(contextOutput) + ' tokens'"></i>
                </div>
                <div v-if="lastCallUsage" class="ctx-ring-legend">
                  <span><i class="dot is-input"></i>输入 {{ fmtTokens(contextUsed) }}</span>
                  <span><i class="dot is-output"></i>输出 {{ fmtTokens(contextOutput) }}</span>
                </div>
                <p v-if="lastCallUsage?.api_model" class="ctx-ring-model">实际调用模型：{{ lastCallUsage.api_model }}</p>
                <div v-if="contextBreakdown" class="ctx-ring-breakdown">
                  <div><span>系统提示词与 Skill</span><span>约 {{ fmtK(contextBreakdown.system) }}</span></div>
                  <div><span>工具定义</span><span>约 {{ fmtK(contextBreakdown.tools) }}</span></div>
                  <div><span>对话与工具结果</span><span>约 {{ fmtK(contextBreakdown.conversation) }}</span></div>
                  <div><span>知识库与记忆</span><span>约 {{ fmtK(contextBreakdown.knowledge) }}</span></div>
                  <div v-if="contextUnattributed > 0"><span>其他／未归类</span><span>约 {{ fmtK(contextUnattributed) }}</span></div>
                  <div v-else-if="contextEstimateOver > 0"><span>估算偏差</span><span>约 {{ fmtK(contextEstimateOver) }}</span></div>
                </div>
                <div v-else-if="lastCallUsage" class="ctx-ring-breakdown">
                  <div><span>系统提示词与 Skill</span><span>—</span></div>
                  <div><span>工具定义</span><span>—</span></div>
                  <div><span>对话与工具结果</span><span>—</span></div>
                  <div><span>知识库与记忆</span><span>—</span></div>
                </div>
                <p class="ctx-ring-note" v-if="contextBreakdown">输入和输出取自模型用量；分类使用通用分词器估算。{{ !contextBreakdown.complete_text ? '图片或文件未纳入分类估算。' : '' }}{{ !contextWindow ? '该次调用的模型窗口未获可靠元数据。' : '' }}累计消耗在右侧状态面板显示。</p>
                <p class="ctx-ring-note" v-else-if="lastCallUsage">这条旧记录没有保存模型窗口与分项数据；发送新消息后将按实际调用展示。累计消耗在右侧状态面板显示。</p>
                <p class="ctx-ring-note" v-else>发送消息后显示实际用量与分项估算。</p>
              </div>
            </div>
          </div>
          <!-- 模型和发送动作固定在输入框右下角。 -->
          <div class="composer-send-group">
          <div ref="modelPickerEl" class="model-picker-shell">
            <button
              type="button"
              class="model-picker"
              :class="{ 'has-error': modelLoadError, open: modelMenuOpen }"
              :title="modelPickerTitle"
              aria-label="选择对话模型"
              :aria-expanded="modelMenuOpen"
              :disabled="sending || modelsLoading"
              @click="modelMenuOpen = !modelMenuOpen"
            >
              <span class="model-picker-label">
                {{ modelsLoading ? '加载模型中…' : (selectedModel?.name || '配置模型供应商') }}
              </span>
              <ChevronDown :size="13" />
            </button>
            <div v-if="modelMenuOpen" class="model-dropdown">
              <div class="model-dropdown-title">对话模型</div>
              <button
                v-for="model in modelOptions"
                :key="model.id"
                type="button"
                class="model-dropdown-item"
                :class="{ selected: model.id === selectedModelId }"
                :disabled="!model.available"
                @click="selectModel(model)"
              >
                <span class="model-status-dot" :class="{ ready: model.available }"></span>
                <span class="model-option-copy">
                  <strong>{{ model.name }}</strong>
                  <small>{{ model.provider_type === 'local' ? '本地' : model.provider }}</small>
                </span>
                <span v-if="!model.available" class="model-unavailable">未配置</span>
                <CheckCircle2 v-else-if="model.id === selectedModelId" :size="14" />
              </button>
              <button type="button" class="model-dropdown-add" @click="manageProviders">
                <Settings2 :size="14" /> 管理模型供应商
              </button>
            </div>
          </div>
            <!-- 生成中显示"停止"按钮：终止当前对话轮（被终止的一轮不保存到记录） -->
            <button type="button" class="btn-send" :class="{ 'btn-stop': sending }"
              :disabled="!sending && (!input.trim() || readingImage || historyLoading || !!chatStore.activeConversation?.archived_at || !selectedModelId)"
              :title="sending ? '停止生成' : '发送'" :aria-label="sending ? '停止生成' : '发送'"
              @click="sending ? stopGeneration() : send()">
              <Transition name="send-icon">
                <Square v-if="sending" key="stop" :size="15" />
                <ArrowUp v-else key="send" :size="20" />
              </Transition>
            </button>
          </div>
        </div>
      </div>
    </div>
    <ChatHome v-if="isHome" @start="useStarter" />
    </div><!-- /.chat-main -->

    <!-- 多智能体状态工作台：计划与 Agent 分层展示，过程产出默认折叠。 -->
    <button v-if="(panelOpen || sourcePreview) && narrowScreen" class="status-panel-backdrop" :aria-label="sourcePreview ? '关闭引用原文' : '关闭状态面板'" tabindex="-1" @click="closeStatusPanel"></button>
    <Transition name="task-panel-drawer">
      <aside
        v-if="panelOpen || sourcePreview"
        class="task-panel"
        id="session-status-panel"
        ref="statusPanelEl"
        :role="narrowScreen ? 'dialog' : 'complementary'"
        :aria-modal="narrowScreen || undefined"
        :aria-label="sourcePreview ? '引用原文' : '会话状态'"
        tabindex="-1"
        @keydown="handleStatusPanelKeydown"
        :class="{ 'is-resizing': panelResizing, 'is-source': sourcePreview }"
        :style="{ width: taskPanelWidth + 'px' }"
      >
      <div
        class="task-panel-resizer"
        title="拖动调整状态栏宽度"
        @pointerdown="startTaskPanelResize"
      ></div>
      <KnowledgeFilePreview v-if="sourcePreview" inline :key="sourcePreview.chunk_id || sourcePreview.file_id + sourcePreview.citation"
        :kb-id="sourcePreview.knowledge_base_id" :file-id="sourcePreview.file_id" :filename="sourcePreview.title"
        :page="sourcePreview.page_start" :excerpt="sourcePreview.excerpt"
        :disabled="sending || historyLoading || !!chatStore.activeConversation?.archived_at"
        @close="closeSource" @ask="askSource" />
      <template v-else>
      <div class="task-panel-header">
        <div>
          <span class="task-panel-title">
            <Loader2 v-if="taskPanel.status === 'running'" :size="14" class="spin" />
            <CheckCircle2 v-else :size="14" />
            会话状态
          </span>
          <span class="task-panel-subtitle">{{ runStateLabel }}</span>
        </div>
        <span class="task-panel-actions">
          <button type="button" class="task-panel-close" :class="{ active: panelPinned }" :aria-pressed="panelPinned" title="固定展开状态面板" @click="togglePanelPin"><Pin :size="14" /></button>
          <button class="task-panel-close" title="收起状态栏" @click="closeStatusPanel">
            <ChevronRight :size="14" />
            <span>收起</span>
          </button>
        </span>
      </div>
      <section class="session-status-card">
        <div class="session-card-heading"><span>当前运行</span><time>{{ runElapsed }}</time></div>
        <strong class="session-run-state">{{ runStateLabel }}</strong>
        <p class="session-model-name">{{ latestAssistant?.meta?.modelName || selectedModel?.name || '尚未选择模型' }}</p>
      </section>
      <SessionSources
        v-if="sourceTurns.length" ref="sourcesEl"
        v-model="sourceTurnId" :turns="sourceTurns"
        @preview="openSource"
      />
      <section class="session-status-card">
        <div class="session-card-heading"><span>最近一次调用 · 上下文</span><strong>{{ contextPct === null ? '—' : contextPct.toFixed(1) + '%' }}</strong></div>
        <div class="session-context-bar"><i :style="{ width: contextInputPct + '%' }"></i></div>
        <p v-if="lastCallUsage" class="session-context-caption">输入 {{ fmtTokens(contextUsed) }} / 当次模型窗口 {{ contextWindow ? fmtTokens(contextWindow) : '未知' }} tokens</p>
        <p v-else class="session-empty">暂无单次调用数据</p>
      </section>
      <section class="session-status-card">
        <div class="session-card-heading"><span>模型用量</span><small>tokens</small></div>
        <dl class="session-usage-grid">
          <div><dt>本轮输入 / 输出</dt><dd>{{ fmtK(currentUsage.input_tokens || 0) }} / {{ fmtK(currentUsage.output_tokens || 0) }}</dd></div>
          <div><dt>会话累计（已记录）</dt><dd>{{ fmtK(conversationUsage.total_tokens) }}</dd></div>
        </dl>
      </section>
      <div v-if="taskPanel.tasks.length" class="task-panel-bar">
        <div class="task-panel-bar-fill" :style="{ width: taskProgress.pct + '%' }"></div>
      </div>

      <section class="workbench-section">
        <button class="workbench-section-header" @click="taskPanel.todosExpanded = !taskPanel.todosExpanded">
          <span><ListChecks :size="14" /> 待办</span>
          <span class="workbench-section-meta">
            {{ taskProgress.done }}/{{ taskProgress.total }}
            <ChevronDown v-if="taskPanel.todosExpanded" :size="14" />
            <ChevronRight v-else :size="14" />
          </span>
        </button>
        <div v-show="taskPanel.todosExpanded" class="todo-list">
          <p v-if="!taskPanel.tasks.length" class="session-empty">本轮暂无任务计划</p>
          <div v-for="t in taskPanel.tasks" :key="'todo-' + t.task_id" class="todo-row" :class="'task-' + t.status">
            <span class="task-status-icon">
              <CheckCircle2 v-if="t.status === 'done'" :size="14" />
              <Square v-else-if="t.status === 'cancelled'" :size="12" aria-label="已停止" />
              <span v-else-if="t.status === 'error'" class="task-error-mark">✕</span>
              <span v-else-if="t.status === 'skipped'" class="task-skip-mark" title="已跳过">⏭</span>
              <Loader2 v-else-if="t.status === 'running'" :size="14" class="spin" />
              <span v-else class="task-pending-dot"></span>
            </span>
            <span class="todo-title">{{ t.goal }}</span>
          </div>
        </div>
      </section>

      <section class="workbench-section">
        <div class="workbench-section-header"><span><FileSearch2 :size="14" /> 产物</span><span>{{ panelArtifacts.length }}</span></div>
        <p v-if="!panelArtifacts.length" class="session-empty">尚无文件或任务产出</p>
        <p v-if="artifactError" class="session-empty" role="alert">{{ artifactError }} <button @click="loadFiles(conversationId)">重试加载</button></p>
        <template v-for="artifact in panelArtifacts" :key="artifact.id">
          <div v-if="artifact.download_url" class="download-artifact">
            <FileSearch2 :size="22" />
            <div><strong>{{ artifact.filename }}</strong><small>{{ Math.max(1, Math.ceil(artifact.size / 1024)) }} KB · 文件</small></div>
            <button @click="previewArtifact = artifact">预览</button>
            <button class="artifact-download-button" :disabled="downloadingFiles.has(artifact.id)" @click="downloadFile(artifact)">{{ downloadingFiles.has(artifact.id) ? '下载中' : '下载' }}</button>
          </div>
          <details v-else class="session-artifact">
            <summary>{{ artifact.title }}</summary>
            <pre>{{ artifact.content }}</pre>
          </details>
        </template>
      </section>

      <section class="workbench-section">
        <button class="workbench-section-header" @click="taskPanel.agentsExpanded = !taskPanel.agentsExpanded">
          <span><Bot :size="14" /> 子智能体</span>
          <span class="workbench-section-meta">
            {{ taskPanel.tasks.length }}
            <ChevronDown v-if="taskPanel.agentsExpanded" :size="14" />
            <ChevronRight v-else :size="14" />
          </span>
        </button>
        <div v-show="taskPanel.agentsExpanded" class="agent-list">
          <p v-if="!taskPanel.tasks.length" class="session-empty">本轮没有委派子智能体</p>
          <article v-for="t in taskPanel.tasks" :key="'agent-' + t.task_id" class="agent-card" :class="'task-' + t.status">
            <button class="agent-card-summary" @click="t.expanded = !t.expanded">
              <span class="agent-avatar"><Bot :size="14" /></span>
              <span class="agent-card-copy">
                <strong>{{ workerLabel(t.worker_hint) }}探索员</strong>
                <small>{{ t.goal }}</small>
              </span>
              <span class="agent-state">
                <CheckCircle2 v-if="t.status === 'done'" :size="14" />
                <Square v-else-if="t.status === 'cancelled'" :size="12" aria-label="已停止" />
                <span v-else-if="t.status === 'error'" class="task-error-mark">✕</span>
                <span v-else-if="t.status === 'skipped'" class="task-skip-mark" title="已跳过">⏭</span>
                <Loader2 v-else-if="t.status === 'running'" :size="14" class="spin" />
                <span v-else class="task-pending-dot"></span>
                <ChevronDown v-if="t.expanded" :size="14" />
                <ChevronRight v-else :size="14" />
              </span>
            </button>
            <div v-show="t.expanded" class="agent-card-detail">
              <div v-if="t.tools.length" class="task-tools">
                <div v-for="(tc, ti) in t.tools" :key="ti" class="task-tool-call">
                  <span class="task-tool-name">Call</span>
                  <span class="task-tool-args">{{ tc }}</span>
                </div>
              </div>
              <div v-if="t.output" class="agent-output">
                <span class="agent-output-label">子任务产出</span>
                <MessageContent class="agent-output-content" :text="t.output" />
              </div>
              <div v-else-if="t.status === 'running'" class="agent-waiting">正在执行并回传结果…</div>
              <div v-else-if="t.status === 'cancelled'" class="agent-waiting">已停止</div>
              <div v-else-if="t.status === 'error'" class="agent-waiting">{{ t.error || '任务执行失败' }}</div>
              <div v-else-if="t.status === 'skipped'" class="agent-waiting">已跳过（{{ t.error || '依赖任务未成功' }}）</div>
              <div v-else-if="t.status === 'pending'" class="agent-waiting">等待调度</div>
            </div>
          </article>
        </div>
      </section>
      </template>
      </aside>
    </Transition>

    <Teleport to="body">
      <div v-if="skillConfigModalOpen" class="modal-overlay" @click.self="closeSkillConfigModal">
        <div class="modal skill-config-modal">
          <div class="skill-config-header">
            <div>
              <span class="skill-config-kicker"><WandSparkles :size="13" /> AGENT SKILLS</span>
              <h3>Skill 配置</h3>
              <p>用工作指令定义 Agent 的做事方式，并只授予完成任务需要的工具。</p>
            </div>
            <button type="button" class="model-config-close" @click="closeSkillConfigModal">×</button>
          </div>

          <div class="skill-config-layout">
            <section class="skill-library-panel">
              <div class="skill-panel-title">
                <div><strong>Skill 库</strong><small>{{ skillOptions.length }} 项</small></div>
                <button type="button" @click="startNewSkill"><Plus :size="13" /> 新建</button>
              </div>
              <div class="skill-library-list">
                <article v-for="skill in skillOptions" :key="skill.id" class="skill-library-card" :class="{ active: editingSkillId === skill.id }">
                  <button type="button" class="skill-library-main" @click="skill.can_edit ? editSkill(skill) : previewBuiltinSkill(skill)">
                    <span class="skill-item-icon"><WandSparkles :size="14" /></span>
                    <span>
                      <strong>{{ skill.name }}</strong>
                      <small>{{ skill.category }} · {{ skill.source === 'builtin' ? '内置' : '自定义' }}</small>
                    </span>
                  </button>
                  <span v-if="skill.can_edit" class="skill-library-actions">
                    <button type="button" title="编辑" @click="editSkill(skill)"><Pencil :size="13" /></button>
                    <button type="button" title="删除" @click="deleteCustomSkill(skill)"><Trash2 :size="13" /></button>
                  </span>
                </article>
              </div>
            </section>

            <form class="skill-editor" @submit.prevent="saveCustomSkill">
              <div class="skill-editor-heading">
                <div>
                  <strong>{{ skillFormReadOnly ? '内置 Skill 预览' : (editingSkillId ? '编辑自定义 Skill' : '创建自定义 Skill') }}</strong>
                  <small>{{ skillFormReadOnly ? '内置配置不可修改，可作为自定义 Skill 的参考。' : '保存后会同步到后端，并出现在对话框选择器中。' }}</small>
                </div>
                <span v-if="skillFormReadOnly" class="builtin-skill-badge"><ShieldCheck :size="12" /> 内置</span>
              </div>

              <div class="skill-form-grid">
                <label>
                  <span>名称</span>
                  <input v-model="customSkillForm.name" type="text" maxlength="80" placeholder="例如：竞品研究" :disabled="skillFormReadOnly" required />
                </label>
                <label>
                  <span>分类</span>
                  <input v-model="customSkillForm.category" type="text" maxlength="32" placeholder="例如：研究" :disabled="skillFormReadOnly" />
                </label>
              </div>
              <label>
                <span>一句话说明</span>
                <input v-model="customSkillForm.description" type="text" maxlength="300" placeholder="告诉用户这个 Skill 适合解决什么问题" :disabled="skillFormReadOnly" />
              </label>
              <label>
                <span>工作指令</span>
                <textarea v-model="customSkillForm.instructions" rows="8" maxlength="20000" placeholder="描述工作步骤、质量标准、输出格式和边界…" :disabled="skillFormReadOnly" required></textarea>
                <small class="model-form-hint">建议写清：先做什么、如何核验、最终交付什么，以及不能做什么。</small>
              </label>

              <fieldset class="skill-tool-fieldset" :disabled="skillFormReadOnly">
                <legend>允许使用的工具</legend>
                <p>未勾选的工具会在模型规划和实际调用两个阶段被拦截。</p>
                <label v-for="tool in skillTools" :key="tool.name" class="skill-tool-option" :class="{ unavailable: !tool.available }">
                  <input v-model="customSkillForm.tool_names" type="checkbox" :value="tool.name" />
                  <span>
                    <strong>{{ tool.name }}</strong>
                    <small>{{ tool.description }}</small>
                  </span>
                  <em>{{ tool.available ? '可用' : '未配置' }}</em>
                </label>
                <div v-if="!skillTools.length" class="skill-empty-state">当前没有已注册工具，Skill 仍可作为工作指令使用。</div>
              </fieldset>

              <div v-if="skillConfigError" class="model-config-error">{{ skillConfigError }}</div>
              <div class="modal-actions">
                <BaseButton @click="closeSkillConfigModal">关闭</BaseButton>
                <BaseButton v-if="skillFormReadOnly" variant="primary" @click="duplicateBuiltinSkill">复制为自定义</BaseButton>
                <BaseButton v-else type="submit" variant="primary" :loading="savingCustomSkill">
                  {{ savingCustomSkill ? '保存中…' : (editingSkillId ? '保存修改' : '创建 Skill') }}
                </BaseButton>
              </div>
            </form>
          </div>
        </div>
      </div>
    </Teleport>
    <BaseDialog v-if="factDraft" title="保存到记忆" :icon="BookmarkPlus" :locked="savingFact" @cancel="factDraft = null">
      <template #description>提炼成一条长期有效的事实或偏好，后续对话可以使用。</template>
      <label class="fact-editor">记忆内容
        <textarea v-model="factDraft.text" autofocus rows="6" maxlength="500" :disabled="savingFact" />
        <small>{{ factDraft.truncated ? '回答较长，已截取前 500 字，请编辑后保存。' : '' }} {{ factDraft.text.length }}/500</small>
      </label>
      <p v-if="factError" role="alert">{{ factError }}</p>
      <template #actions>
        <BaseButton :disabled="savingFact" @click="factDraft = null">取消</BaseButton>
        <BaseButton variant="primary" :loading="savingFact" :disabled="!factDraft.text.trim()" @click="saveFact">保存记忆</BaseButton>
      </template>
    </BaseDialog>
    <ArtifactPreview v-if="previewArtifact" :artifact="previewArtifact" @close="previewArtifact = null" @download="downloadFile" />
  </div>
</template>

<script setup>
import BaseButton from '../components/ui/BaseButton.vue'
import { usePreferredReducedMotion, useResizeObserver } from '@vueuse/core'
import { useSmartScroll } from '../composables/useSmartScroll'
import { inject, ref, reactive, computed, watch, nextTick, onActivated, onMounted, onUnmounted } from 'vue'
import { buildTraceRows, traceRowStatus } from '../utils/agent-trace.js'
import { appendWorkArtifact, buildHistoryWorkItems } from '../utils/work-progress.js'
import { interruptTasks, latestContextUsage, mergeTasks, messageUsage, sessionUsage, shouldAutoOpen, statusArtifacts, sourceHistory } from '../utils/session-status.js'
import { useRouter, useRoute } from 'vue-router'
import { useChatStore } from '../stores/chat'
import ComposerPicker from '../components/ComposerPicker.vue'
import MessageContent from '../components/MessageContent.vue'
import BaseDialog from '../components/ui/BaseDialog.vue'
import { notifyKey } from '../composables/useToasts'
import { BookmarkPlus } from 'lucide-vue-next'
import {
  ArrowDown,
  ImagePlus,
  ArrowUp,
  Bot,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Square,
  Sparkles,
  ChevronRight,
  Copy,
  FileSearch2,
  ListChecks,
  Layers3,
  Loader2,
  LoaderCircle,
  Minimize2,
  Pencil,
  Pin,
  Plus,
  RotateCcw,
  Search,
  Settings2,
  ShieldCheck,
  Trash2,
  WandSparkles,
  X,
} from 'lucide-vue-next'
import api from '../api'
import { useTaskCenter } from '../composables/useTaskCenter'
import TaskTrigger from '../components/TaskTrigger.vue'
import ThemeSwitch from '../components/ThemeSwitch.vue'
import ChatHome from '../components/ChatHome.vue'
import KnowledgeScope from '../components/KnowledgeScope.vue'
import AgentTrace from '../components/AgentTrace.vue'
import MessageFeedback from '../components/MessageFeedback.vue'
const canObserve = ref(false)
onMounted(async () => {
  try { canObserve.value = !!(await api.get('/chat/observability')).can_view } catch { /* No operator access. */ }
})
import WorkProgress from '../components/WorkProgress.vue'
import SessionSources from '../components/SessionSources.vue'
import KnowledgeFilePreview from '../components/KnowledgeFilePreview.vue'
import ArtifactPreview from '../components/ArtifactPreview.vue'
import { artifactRoute } from '../utils/artifact-preview.js'

// 意图 → 中文展示名（与后端 intent_done 步骤文案保持一致）
const INTENT_LABELS = {
  knowledge_qa: '知识库问答',
  tool_use: '联网/工具查询',
  complex_task: '复杂任务',
  direct: '直接回答',
  chitchat: '闲聊',
  multi_agent: '多智能体',
  deepagents: '智能体',
}
function intentLabel(intent) {
  return INTENT_LABELS[intent] || intent
}

// Agent 路径徽标：本轮实际走了哪条执行链路
const MODE_LABELS = {
  deepagents: 'DeepAgents',
  multi: '多智能体',
  single: '单 Agent',
  dynamic: '动态',
}
function modeLabel(mode) {
  return MODE_LABELS[mode] || mode || ''
}

const chatStore = useChatStore()
const router = useRouter()
const route = useRoute()
const taskCenter = useTaskCenter()
const knowledgeScope = ref({ mode: 'auto' })
const messages = ref([])

// Discard empty placeholders, but keep failures even when no answer token arrived.
function isVisibleMessage(msg, index) {
  if (msg?.role !== 'assistant') return msg?.role === 'user'
  if (msg.content || msg.error || msg.stopped || (sending.value && index === messages.value.length - 1)) return true
  return msg.workItems?.some(item => item.is_error) || buildTraceRows(msg.traceEvents).some(row => traceRowStatus(row) === 'error')
}

const sourcePreview = ref(null)
const notify = inject(notifyKey, () => {})
const factDraft = ref(null)
const savingFact = ref(false)
const factError = ref('')
function prepareFact(msg) {
  factError.value = ''
  factDraft.value = { text: msg.content.slice(0, 500), truncated: msg.content.length > 500, source: conversationId.value }
}
async function saveFact() {
  const draft = factDraft.value
  if (!draft?.text.trim() || savingFact.value) return
  savingFact.value = true
  factError.value = ''
  try {
    await api.post('/memory/facts', { fact: draft.text.trim(), source_conversation_id: draft.source })
    if (factDraft.value === draft) {
      factDraft.value = null
      notify('已保存到长期记忆。')
    }
  } catch (err) {
    const detail = err.response?.data?.detail
    factError.value = err.response?.status === 405 ? '当前后端尚未启用手动保存记忆，请更新后端后重试。'
      : typeof detail === 'string' ? detail : '保存失败，请稍后重试。'
  } finally { savingFact.value = false }
}

let sourceTrigger
async function openSource(source) {
  if (!sourcePreview.value) sourceTrigger = document.activeElement
  sourcePreview.value = source
  await nextTick()
  statusPanelEl.value?.querySelector('.preview-header [autofocus]')?.focus({ preventScroll: true })
}
async function closeSource() {
  sourcePreview.value = null
  await nextTick()
  if (sourceTrigger?.isConnected) sourceTrigger.focus({ preventScroll: true })
  else if (panelOpen.value) sourcesEl.value?.reveal()
  else statusToggleEl.value?.focus({ preventScroll: true })
  sourceTrigger = null
}
function askSource({ fileId, prompt }) {
  applyQuestion({ baseId: sourcePreview.value.knowledge_base_id, fileId, prompt })
  sourcePreview.value = null
  sourceTrigger = null
  if (narrowScreen.value) panelOpen.value = false
}
function applyQuestion({ baseId, fileId, prompt }) {
  knowledgeScope.value = { mode: 'selected', base_id: baseId, file_id: fileId || null }
  if (prompt) input.value = input.value ? input.value + '\n\n' + prompt : prompt
  nextTick(() => { autoResize(false); inputEl.value?.focus() })
}
function consumeQuestion() {
  const draft = chatStore.draft
  if (!draft?.question) return
  applyQuestion(draft.question)
  delete draft.question
}

const input = ref('')
const sending = ref(false)
const historyLoading = ref(false)
const isHome = computed(() => !messages.value.length && !sending.value && !historyLoading.value)

function useStarter({ id, prompt }) {
  if (id === 'research' && !deepResearch.value) toggleDeepResearch()
  input.value = prompt
  nextTick(() => { autoResize(); inputEl.value?.focus() })
}
// AbortController only detaches this view; cancellation uses the server endpoint.
let currentAbort = null
let currentStreamId = null
let stopRequested = false
const connectionState = ref('')
let conversationLoad = 0
// 深度研究开关：选中后本轮请求走 DeepAgents 工作流（deep_research=true）
const deepResearch = ref(false)
const conversationId = ref(null)
const hasVisibleUnfinishedTurn = computed(() => (
  !sending.value
  && !!conversationId.value
  && messages.value.length > 0
  && messages.value[messages.value.length - 1]?.role === 'user'
  && !messages.value[messages.value.length - 1]?.cancelled
))
const msgContainer = ref(null)
const inputEl = ref(null)
const picker = ref(null)
const composer = ref(null)
const messageColumn = ref(null)
const reducedMotion = usePreferredReducedMotion()
const { following, onScroll, jumpToLatest, inspectStep } = useSmartScroll(msgContainer, messageColumn, sourcePreview)
const copiedMessageIndex = ref(null)
let copyFeedbackTimer = null

// ── 图片输入：粘贴 / 上传，随对话请求以 data URL 发出 ──
const attachedImage = ref(null)        // 当前待发送图片的 data URL
const imageError = ref('')
const fileInput = ref(null)
const MAX_IMAGE_BYTES = 8 * 1024 * 1024  // 8MB 上限，避免请求体过大

const readingImage = ref(false)
const canAttach = computed(() => !sending.value && !historyLoading.value && !chatStore.activeConversation?.archived_at)
let imageReader = null
const isOverDropZone = ref(false)
function onFileDrag(event) {
  if (!event.dataTransfer.types.includes('Files')) return
  event.preventDefault()
  event.dataTransfer.dropEffect = canAttach.value ? 'copy' : 'none'
  isOverDropZone.value = true
}
function onFileLeave(event) {
  if (!event.currentTarget.contains(event.relatedTarget)) isOverDropZone.value = false
}
function onFileDrop(event) {
  isOverDropZone.value = false
  if (!event.dataTransfer.types.includes('Files')) return
  event.preventDefault()
  const files = event.dataTransfer.files
  if (!canAttach.value || !files.length) return
  if (files.length > 1) { imageError.value = '每次只能添加一张图片'; return }
  _readImageFile(files[0])
  inputEl.value?.focus()
}

function _readImageFile(file) {
  if (!file || !canAttach.value) return
  imageError.value = ''
  if (!file.type.startsWith('image/')) {
    imageError.value = '请选择图片文件'
    return
  }
  if (file.size > MAX_IMAGE_BYTES) {
    imageError.value = '图片不能超过 8MB'
    return
  }
  imageReader?.abort()
  const reader = new FileReader()
  imageReader = reader
  readingImage.value = true
  reader.onloadend = () => { readingImage.value = false; imageReader = null }
  reader.onload = () => { attachedImage.value = reader.result }
  reader.onerror = () => { imageError.value = '图片读取失败' }
  reader.readAsDataURL(file)
}

function onPaste(event) {
  const items = event.clipboardData?.items
  if (!items) return
  for (const it of items) {
    if (it.type.startsWith('image/')) {
      event.preventDefault()
      _readImageFile(it.getAsFile())
      return
    }
  }
}

function onFilePicked(event) {
  const f = event.target.files?.[0]
  _readImageFile(f)
  event.target.value = ''  // 允许重复选同一文件
}

function removeImage() {
  imageReader?.abort()
  attachedImage.value = null
  imageError.value = ''
}

async function copyMessage(content, index) {
  if (!content) return
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(content)
    } else {
      const textarea = document.createElement('textarea')
      textarea.value = content
      textarea.style.position = 'fixed'
      textarea.style.opacity = '0'
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      textarea.remove()
    }
    copiedMessageIndex.value = index
    if (copyFeedbackTimer) window.clearTimeout(copyFeedbackTimer)
    copyFeedbackTimer = window.setTimeout(() => {
      copiedMessageIndex.value = null
      copyFeedbackTimer = null
    }, 1600)
  } catch {
    copiedMessageIndex.value = null
  }
}

const TASK_PANEL_WIDTH_KEY = 'easyrag-task-panel-width'
const savedTaskPanelWidth = Number(localStorage.getItem(TASK_PANEL_WIDTH_KEY) || 340)
const taskPanelWidth = ref(
  Number.isFinite(savedTaskPanelWidth)
    ? Math.min(520, Math.max(280, savedTaskPanelWidth))
    : 340
)
const panelResizing = ref(false)
let panelResizeMoveHandler = null
let panelResizeUpHandler = null

function stopTaskPanelResize() {
  if (!panelResizing.value) return
  panelResizing.value = false
  document.body.classList.remove('task-panel-resizing')
  if (panelResizeMoveHandler) window.removeEventListener('pointermove', panelResizeMoveHandler)
  if (panelResizeUpHandler) window.removeEventListener('pointerup', panelResizeUpHandler)
  if (panelResizeUpHandler) window.removeEventListener('pointercancel', panelResizeUpHandler)
  panelResizeMoveHandler = null
  panelResizeUpHandler = null
  localStorage.setItem(TASK_PANEL_WIDTH_KEY, String(taskPanelWidth.value))
}

function startTaskPanelResize(event) {
  if (event.button !== 0) return
  event.preventDefault()
  const startX = event.clientX
  const startWidth = taskPanelWidth.value
  panelResizing.value = true
  document.body.classList.add('task-panel-resizing')
  panelResizeMoveHandler = moveEvent => {
    const nextWidth = startWidth + startX - moveEvent.clientX
    taskPanelWidth.value = Math.min(520, Math.max(280, Math.round(nextWidth)))
  }
  panelResizeUpHandler = stopTaskPanelResize
  window.addEventListener('pointermove', panelResizeMoveHandler)
  window.addEventListener('pointerup', panelResizeUpHandler, { once: true })
  window.addEventListener('pointercancel', panelResizeUpHandler, { once: true })
}

// 对话模型目录由后端环境配置生成；浏览器只保存公开 model_id，不接触供应商密钥。
const MODEL_STORAGE_KEY = 'easyrag-chat-model-id'
const modelOptions = ref([])
const agentOptions = ref([])
const selectedAgentId = ref('')
const agentLoadError = ref('')
const selectedAgent = computed(() => agentOptions.value.find(a => a.id === selectedAgentId.value))
async function loadAgents() {
  try { const result = await api.get('/agents'); agentOptions.value = result.agents || []; agentLoadError.value = '' }
  catch { agentLoadError.value = '智能体目录加载失败，可前往管理页重试' }
}
async function changeAgent() {
  const agent = selectedAgent.value
  if (agent) deepResearch.value = agent.mode === 'deepagents'
  if (agent?.model_id) {
    await loadModels(agent.model_id)
    if (!modelOptions.value.some(m => m.id === agent.model_id && m.available)) {
      selectedModelId.value = ''
      modelLoadError.value = '智能体配置的模型不可用，请配置模型或重新选择'
    }
  }
}
function toggleDeepResearch() {
  // An explicit profile owns its execution mode. Switching this legacy toggle
  // opts back into automatic routing rather than silently ignoring the UI.
  selectedAgentId.value = ''
  deepResearch.value = !deepResearch.value
}
async function consumeAgentRoute() {
  if (route.path !== '/' || sending.value) return
  const id = typeof route.query.agent === 'string' ? route.query.agent : ''
  const model = typeof route.query.model === 'string' ? route.query.model : ''
  if (!id && !model) return false
  await loadAgents()
  if (id) { selectedAgentId.value = id; await changeAgent() }
  if (model) await loadModels(model)
  const query = {...route.query}; delete query.agent; delete query.model
  await router.replace({path:'/',query})
  return true
}
watch(() => [route.path, route.query.agent, route.query.model], consumeAgentRoute)
const selectedModelId = ref(localStorage.getItem(MODEL_STORAGE_KEY) || '')
const modelsLoading = ref(true)
const modelLoadError = ref('')
const modelMenuOpen = ref(false)
const modelPickerEl = ref(null)
const { openProviders, modelChange } = inject('modelSettings')
watch(modelChange, change => {
  if (route.path === '/') void loadModels(change.selected)
})
const selectedModel = computed(() => (
  modelOptions.value.find(model => model.id === selectedModelId.value) || null
))

// ── 上下文占用环形指示器 ──
// 单次调用的输入占用与整轮累计消耗独立记录；旧记录不推算占用。
const ctxRingOpen = ref(false)
const ctxRingEl = ref(null)
const lastCallUsage = computed(() => latestContextUsage(messages.value))
const contextUsed = computed(() => lastCallUsage.value?.input_tokens || 0)
const contextOutput = computed(() => lastCallUsage.value?.output_tokens || 0)
const contextWindow = computed(() => Number(lastCallUsage.value?.context_window) || 0)
const contextBreakdown = computed(() => {
  const value = lastCallUsage.value?.breakdown
  return value && ['system', 'tools', 'conversation', 'knowledge'].every(key => Number.isFinite(value[key])) ? value : null
})
const contextEstimatedTotal = computed(() => contextBreakdown.value
  ? ['system', 'tools', 'conversation', 'knowledge'].reduce((sum, key) => sum + contextBreakdown.value[key], 0)
  : 0)
const contextUnattributed = computed(() => contextBreakdown.value ? Math.max(0, contextUsed.value - contextEstimatedTotal.value) : 0)
const contextEstimateOver = computed(() => contextBreakdown.value ? Math.max(0, contextEstimatedTotal.value - contextUsed.value) : 0)
const contextPct = computed(() => {
  if (!contextWindow.value || !lastCallUsage.value) return null
  return (contextUsed.value / contextWindow.value) * 100
})
const contextTone = computed(() => {
  const pct = contextPct.value
  if (pct === null) return ''
  if (pct > 85) return 'is-hot'
  if (pct > 65) return 'is-warm'
  return ''
})
const contextRingDash = computed(() => {
  const c = 2 * Math.PI * 8
  const used = contextPct.value === null ? 0 : Math.min(1, contextPct.value / 100) * c
  return `${used.toFixed(2)} ${(c - used).toFixed(2)}`
})
const contextInputPct = computed(() => (
  contextWindow.value ? Math.min(100, contextUsed.value / contextWindow.value * 100) : 0
))
const contextOutputPct = computed(() => (
  contextWindow.value ? Math.min(100 - contextInputPct.value, contextOutput.value / contextWindow.value * 100) : 0
))
const contextRingTitle = computed(() => {
  if (!lastCallUsage.value) return '暂无最近一次调用的上下文数据'
  if (!contextWindow.value) return `最近一次调用输入 ${fmtK(contextUsed.value)} tokens；模型窗口未知`
  return `上下文占用 ${contextPct.value.toFixed(1)}% · ${fmtK(contextUsed.value)}/${fmtK(contextWindow.value)}`
})
function fmtK(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}K`
  return String(n)
}
function fmtTokens(n) {
  return Number(n || 0).toLocaleString('en-US')
}
const modelPickerTitle = computed(() => {
  if (modelLoadError.value) return modelLoadError.value
  if (selectedModel.value) return `${selectedModel.value.provider} · ${selectedModel.value.name}`
  return '配置模型供应商'
})

let modelLoadVersion = 0
async function loadModels(preferredModelId = '') {
  const version = ++modelLoadVersion
  modelsLoading.value = true
  modelLoadError.value = ''
  try {
    const data = await api.get('/chat/models')
    if (version !== modelLoadVersion) return
    modelOptions.value = data.models || []
    const available = modelOptions.value.filter(model => model.available)
    const requested = available.find(model => model.id === preferredModelId)
    const saved = available.find(model => model.id === selectedModelId.value)
    const preferred = available.find(model => model.id === data.default_model_id)
    selectedModelId.value = (requested || saved || preferred || available[0])?.id || ''
  } catch (error) {
    if (version !== modelLoadVersion) return
    modelOptions.value = []
    selectedModelId.value = ''
    modelLoadError.value = `模型列表加载失败：${error.message}`
  } finally {
    if (version === modelLoadVersion) modelsLoading.value = false
  }
}

watch(selectedModelId, (modelId) => {
  if (modelId) localStorage.setItem(MODEL_STORAGE_KEY, modelId)
  else localStorage.removeItem(MODEL_STORAGE_KEY)
})

function selectModel(model) {
  if (!model.available) return
  selectedModelId.value = model.id
  modelMenuOpen.value = false
}

function manageProviders() {
  modelMenuOpen.value = false
  openProviders()
}

function closeModelMenuOnOutsideClick(event) {
  for (const [el, openRef] of [[modelPickerEl, modelMenuOpen], [skillPickerEl, skillMenuOpen], [ctxRingEl, ctxRingOpen]]) {
    if (el.value && !el.value.contains(event.target)) openRef.value = false
  }
}

// Skill 目录和选择结果都只保存公开 ID；指令与工具权限由后端在每次请求时重新解析。
const SKILL_STORAGE_KEY = 'easyrag-chat-skill-ids'
let storedSkillIds = []
try {
  const parsed = JSON.parse(localStorage.getItem(SKILL_STORAGE_KEY) || '[]')
  if (Array.isArray(parsed)) storedSkillIds = parsed.filter(item => typeof item === 'string')
} catch { /* 损坏的本地缓存直接忽略 */ }

const skillOptions = ref([])
const skillTools = ref([])
const selectedSkillIds = ref(storedSkillIds)
const maxSelectedSkills = ref(10)
const skillsLoading = ref(true)
const skillLoadError = ref('')
const skillMenuOpen = ref(false)
const skillPickerEl = ref(null)
const skillSearch = ref('')
const skillConfigModalOpen = ref(false)
const savingCustomSkill = ref(false)
const skillBodyLoading = ref(false)
const skillConfigError = ref('')
const editingSkillId = ref('')
const skillFormReadOnly = ref(false)
const customSkillForm = reactive({
  name: '',
  description: '',
  instructions: '',
  tool_names: [],
  category: '自定义',
  icon: 'sparkles',
})

const selectedSkills = computed(() => selectedSkillIds.value
  .map(id => skillOptions.value.find(skill => skill.id === id))
  .filter(Boolean))
const filteredSkills = computed(() => {
  const query = skillSearch.value.trim().toLowerCase()
  if (!query) return skillOptions.value
  return skillOptions.value.filter(skill => [
    skill.name,
    skill.description,
    skill.category,
    ...(skill.tool_names || []),
  ].some(value => String(value || '').toLowerCase().includes(query)))
})

watch(selectedSkillIds, (ids) => {
  localStorage.setItem(SKILL_STORAGE_KEY, JSON.stringify(ids))
}, { deep: true })

async function loadSkills(preferredSkillId = '') {
  skillsLoading.value = true
  skillLoadError.value = ''
  try {
    const data = await api.get('/chat/skills')
    skillOptions.value = data.skills || []
    skillTools.value = data.tools || []
    maxSelectedSkills.value = data.max_selected || 10
    const validIds = new Set(skillOptions.value.map(skill => skill.id))
    selectedSkillIds.value = selectedSkillIds.value
      .filter(id => validIds.has(id))
      .slice(0, maxSelectedSkills.value)
    if (
      preferredSkillId
      && validIds.has(preferredSkillId)
      && !selectedSkillIds.value.includes(preferredSkillId)
      && selectedSkillIds.value.length < maxSelectedSkills.value
    ) {
      selectedSkillIds.value = [...selectedSkillIds.value, preferredSkillId]
    }
  } catch (error) {
    skillOptions.value = []
    skillTools.value = []
    selectedSkillIds.value = []
    skillLoadError.value = error.response?.data?.detail || `Skill 列表加载失败：${error.message}`
  } finally {
    skillsLoading.value = false
  }
}

function toggleSkillMenu() {
  modelMenuOpen.value = false
  skillMenuOpen.value = !skillMenuOpen.value
}

function toggleSkill(skill) {
  if (selectedSkillIds.value.includes(skill.id)) {
    removeSkill(skill.id)
    return
  }
  if (selectedSkillIds.value.length >= maxSelectedSkills.value) return
  selectedSkillIds.value = [...selectedSkillIds.value, skill.id]
}

function removeSkill(skillId) {
  selectedSkillIds.value = selectedSkillIds.value.filter(id => id !== skillId)
}

function assignSkillForm(skill = null) {
  Object.assign(customSkillForm, {
    name: skill?.name || '',
    description: skill?.description || '',
    // 渐进式披露：列表接口不返回正文，需要时经 /skills/{slug}/content 单独拉取
    instructions: skill?.body || '',
    tool_names: [...(skill?.tool_names || [])],
    category: skill?.category || '自定义',
    icon: skill?.icon || 'sparkles',
  })
}

// 编辑/预览时按需拉取 SKILL.md 正文（列表响应只有摘要，见后端 ChatSkillInfo）
async function loadSkillBody(skill) {
  if (!skill?.slug && !skill?.id) return skill
  skillBodyLoading.value = true
  try {
    const detail = await api.get(`/chat/skills/${skill.slug || skill.id}/content`)
    return { ...skill, ...detail }
  } catch (error) {
    skillConfigError.value = error.response?.data?.detail || `Skill 正文加载失败：${error.message}`
    return skill
  } finally {
    skillBodyLoading.value = false
  }
}

function startNewSkill() {
  editingSkillId.value = ''
  skillFormReadOnly.value = false
  skillConfigError.value = ''
  assignSkillForm()
}

async function previewBuiltinSkill(skill) {
  editingSkillId.value = skill.id
  skillFormReadOnly.value = true
  skillConfigError.value = ''
  assignSkillForm(await loadSkillBody(skill))
}

async function editSkill(skill) {
  editingSkillId.value = skill.id
  skillFormReadOnly.value = false
  skillConfigError.value = ''
  assignSkillForm(await loadSkillBody(skill))
}

function duplicateBuiltinSkill() {
  customSkillForm.name = `${customSkillForm.name} 副本`
  editingSkillId.value = ''
  skillFormReadOnly.value = false
  skillConfigError.value = ''
}

async function openSkillConfigModal() {
  skillMenuOpen.value = false
  skillConfigModalOpen.value = true
  const firstCustom = skillOptions.value.find(skill => skill.can_edit)
  if (firstCustom) await editSkill(firstCustom)
  else startNewSkill()
}

function closeSkillConfigModal() {
  if (savingCustomSkill.value) return
  skillConfigModalOpen.value = false
  skillConfigError.value = ''
}

async function saveCustomSkill() {
  if (savingCustomSkill.value || skillFormReadOnly.value) return
  savingCustomSkill.value = true
  skillConfigError.value = ''
  const payload = {
    name: customSkillForm.name.trim(),
    description: customSkillForm.description.trim(),
    instructions: customSkillForm.instructions.trim(),
    tool_names: [...customSkillForm.tool_names],
    category: customSkillForm.category.trim() || '自定义',
    icon: customSkillForm.icon || 'sparkles',
  }
  try {
    const saved = editingSkillId.value
      ? await api.put(`/chat/skills/${editingSkillId.value}`, payload)
      : await api.post('/chat/skills', payload)
    await loadSkills(saved.id)
    editSkill(skillOptions.value.find(skill => skill.id === saved.id) || saved)
  } catch (error) {
    skillConfigError.value = error.response?.data?.detail || error.message || 'Skill 保存失败'
  } finally {
    savingCustomSkill.value = false
  }
}

async function deleteCustomSkill(skill) {
  if (!window.confirm(`确定删除自定义 Skill“${skill.name}”吗？`)) return
  skillConfigError.value = ''
  try {
    await api.delete(`/chat/skills/${skill.id}`)
    removeSkill(skill.id)
    await loadSkills()
    startNewSkill()
  } catch (error) {
    skillConfigError.value = error.response?.data?.detail || error.message || 'Skill 删除失败'
  }
}

// 状态步骤面板（思考过程时间线）
// statusSteps 只是当前轮次的缓冲——status 事件实时落到当前 assistant 消息的
// msg.steps 上（随消息保留，渲染在答案上方，不会被下一轮清空覆盖）
const statusSteps = ref([])

// 有序执行时间线自增 id：ChatView 按 SSE 到达顺序维护，WorkProgress 据此重建步骤链
let _workWid = 0

// 消息列表渲染 key：不能用 ts —— send() 里 user/assistant 两条消息同毫秒 push、
// 历史消息 created_at 只有秒级精度，都可能撞 key，Vue 撞 key 后 DOM 会错乱
// （表现为流式期间上一条消息的进度条/meta 块“多出来”挂在用户气泡上方）。
let _msgUid = 0
const nextMsgUid = () => `msg-${++_msgUid}`

// Panel preferences live outside per-turn data, so sending never closes it.
const PANEL_PREF_KEY = 'easyrag-status-panel'
let panelPreference = {}
try { panelPreference = JSON.parse(localStorage.getItem(PANEL_PREF_KEY) || '{}') || {} } catch { /* default */ }
const panelOpen = ref(!!panelPreference.visible || !!panelPreference.pinned)
const panelPinned = ref(!!panelPreference.pinned)
const dismissedThisRun = ref(false)
const statusToggleEl = ref(null)
const statusPanelEl = ref(null)
const sourcesEl = ref(null)
const sourceTurns = computed(() => sourceHistory(messages.value))
const sourceTurnId = ref(null)
watch(() => sourceTurns.value[0]?.uid, () => { sourceTurnId.value = null })

async function showAnswerSources(uid) {
  sourcePreview.value = null
  sourceTurnId.value = uid
  panelOpen.value = true
  await nextTick()
  sourcesEl.value?.reveal()
}

const screenQuery = window.matchMedia('(max-width: 760px)')
const narrowScreen = ref(screenQuery.matches)
const updateScreen = () => { narrowScreen.value = screenQuery.matches }
screenQuery.addEventListener('change', updateScreen)
function savePanelPreference() {
  localStorage.setItem(PANEL_PREF_KEY, JSON.stringify({ visible: panelOpen.value, pinned: panelPinned.value }))
}
function closeStatusPanel() {
  if (sourcePreview.value) { closeSource(); return }
  panelOpen.value = false
  panelPinned.value = false
  dismissedThisRun.value = true
  savePanelPreference()
  nextTick(() => statusToggleEl.value?.focus())
}
function toggleStatusPanel() {
  if (sourcePreview.value) { sourcePreview.value = null; panelOpen.value = true; return }
  if (panelOpen.value) closeStatusPanel()
  else { panelOpen.value = true; savePanelPreference() }
}
function togglePanelPin() {
  panelPinned.value = !panelPinned.value
  panelOpen.value = true
  savePanelPreference()
}
function autoOpenStatusPanel(hasActivity) {
  if (shouldAutoOpen({ dismissed: dismissedThisRun.value, narrow: narrowScreen.value, pinned: panelPinned.value }, hasActivity)) panelOpen.value = true
}
watch([panelOpen, narrowScreen], ([open, narrow]) => {
  if (open && narrow) nextTick(() => statusPanelEl.value?.focus())
}, { immediate: true })
function handleStatusPanelKeydown(event) {
  if (event.key === 'Escape') { event.preventDefault(); closeStatusPanel(); return }
  if (!narrowScreen.value || event.key !== 'Tab') return
  const nodes = [...statusPanelEl.value.querySelectorAll('button, select, a[href], summary, [tabindex="0"]')].filter(el => !el.disabled && el.getClientRects().length)
  const first = nodes[0], last = nodes[nodes.length - 1]
  if (event.shiftKey && (document.activeElement === first || document.activeElement === statusPanelEl.value)) { event.preventDefault(); last?.focus() }
  else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus() }
}
const runStartedAt = ref(0)
const runFinishedAt = ref(0)
const statusNow = ref(Date.now())
const statusTimer = setInterval(() => { if (sending.value) statusNow.value = Date.now() }, 1000)
onUnmounted(() => { clearInterval(statusTimer); screenQuery.removeEventListener('change', updateScreen) })

// Task list and execution data are reset for each new turn.
const taskPanel = ref({
  run_id: '',
  status: 'idle',
  todosExpanded: true,
  agentsExpanded: true,
  tasks: [],
})
function emptyTaskPanel() {
  return {
    run_id: '',
    status: 'idle',
    todosExpanded: true,
    agentsExpanded: true,
    tasks: [],
  }
}
function findTask(taskId) {
  return taskPanel.value.tasks.find(t => t.task_id === taskId)
}
function setTaskStatus(taskId, status) {
  const t = findTask(taskId)
  if (t) t.status = status
}

// worker 名 → 友好标签
const WORKER_LABELS = { rag: '知识库', legal: '法律', code: '代码' }
function workerLabel(hint) {
  return WORKER_LABELS[hint] || hint || '通用'
}

// 任务面板进度：已完成数 / 总数
const taskProgress = computed(() => {
  const tasks = taskPanel.value.tasks
  if (!tasks.length) return { done: 0, total: 0, pct: 0 }
  const done = tasks.filter(t => ['done', 'error', 'skipped', 'cancelled'].includes(t.status)).length
  return { done, total: tasks.length, pct: Math.round(done / tasks.length * 100) }
})
const latestAssistant = computed(() => [...messages.value].reverse().find(m => m.role === 'assistant'))
const currentUsage = computed(() => messageUsage(latestAssistant.value))
const conversationUsage = computed(() => sessionUsage(messages.value))
const generatedFiles = ref([])
const previewArtifact = ref(null)
const artifactError = ref('')
const downloadingFiles = ref(new Set())
async function loadFiles(id) {
  if (!id) return
  try {
    const data = await api.get(`/artifacts/${id}`)
    if (conversationId.value === id) {
      generatedFiles.value = data.artifacts || []
      artifactError.value = ''
    }
  } catch {
    if (conversationId.value === id) artifactError.value = '文件列表加载失败，请重试'
  }
}
async function downloadFile(artifact) {
  downloadingFiles.value.add(artifact.id)
  artifactError.value = ''
  try {
    // Only accept our authenticated download route, never a model-provided URL.
    const { data } = await api.getBlob(artifactRoute(artifact))
    const url = URL.createObjectURL(data)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = artifact.filename
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  } catch {
    artifactError.value = '下载失败，请重试；文件可能已被删除'
  } finally {
    downloadingFiles.value.delete(artifact.id)
  }
}
const panelArtifacts = computed(() => [...generatedFiles.value, ...statusArtifacts(latestAssistant.value, taskPanel.value.tasks)])
watch(() => panelArtifacts.value.length, (count, previous) => { if (sending.value && count > previous) autoOpenStatusPanel(true) })
const runElapsed = computed(() => {
  const seconds = sending.value ? Math.max(0, (statusNow.value - runStartedAt.value) / 1000)
    : latestAssistant.value?.meta?.elapsed ?? (runFinishedAt.value ? (runFinishedAt.value - runStartedAt.value) / 1000 : null)
  return seconds == null ? '—' : `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
})
const runStateLabel = computed(() => {
  const message = latestAssistant.value
  if (message?.stopped) return '已停止'
  if (message?.error) return '执行失败'
  if (sending.value) {
    const event = [...(message?.traceEvents || [])].reverse().find(e => e.metadata?.stage !== 'model_usage')
    if (event?.metadata?.stage === 'generate') return '正在生成回答'
    if (event?.type === 'reasoning_summary') return '正在分析'
    if (['tool_call', 'code_execution', 'file_operation'].includes(event?.type)) return '正在执行工具'
    if (event?.type === 'tool_result') return '正在整理工具结果'
    return message?.content ? '正在生成回答' : '正在处理'
  }
  if (taskPanel.value.tasks.some(t => t.status === 'error')) return '部分任务失败'
  return message?.content ? '已完成' : '等待提问'
})

function frontendTaskStatus(status) {
  if (status === 'completed' || status === 'done' || status === 'done_with_concerns') return 'done'
  if (status === 'failed' || status === 'error' || status === 'blocked') return 'error'
  if (status === 'running') return 'running'
  if (status === 'skipped') return 'skipped'
  if (status === 'cancelled') return 'cancelled'
  return 'pending'
}

// 子任务产出 → 主对话框只展示总结性一句话（全文在右侧任务面板）
function summarizeWorkerOutput(text) {
  const flat = String(text || '').replace(/\s+/g, ' ').trim()
  if (!flat) return ''
  return flat.length > 120 ? `${flat.slice(0, 120)}…` : flat
}

function taskFromRun(task, agentRuns) {
  const agent = (agentRuns || []).find(item => item.task_id === task.task_id)
  return {
    task_id: task.task_id,
    goal: task.goal,
    worker_hint: task.worker_hint || agent?.worker_name || '',
    status: frontendTaskStatus(task.status),
    tools: [],
    output: agent?.output_summary || '',
    error: task.error_summary || agent?.error_summary || '',
    expanded: false,
  }
}

// 流式进行中: 最后一条 assistant 消息是否已开始收到内容
const lastAssistantHasContent = computed(() => {
  const last = messages.value[messages.value.length - 1]
  return !!(last && last.role === 'assistant' && last.content)
})

const lastAssistantHasProgress = computed(() => {
  const last = messages.value[messages.value.length - 1]
  return !!(last && last.role === 'assistant' && (last.traceEvents?.length || last.progressSummaries?.length || last.workItems?.length))
})

function animateFirstSend(before) {
  const el = composer.value
  if (!before || !el?.isConnected || reducedMotion.value === 'reduce') return
  nextTick(() => {
    if (isHome.value || !el.isConnected) return
    const after = el.getBoundingClientRect()
    const style = getComputedStyle(el)
    const offset = 'translate(' + (before.left - after.left) + 'px, ' + (before.top - after.top) + 'px)'
    el.animate([{ transform: offset }, { transform: 'none' }], {
      duration: parseFloat(style.getPropertyValue('--motion-slow')),
      easing: style.getPropertyValue('--ease-out').trim(),
    })
  })
}

let resizeAnimation
let inputWidth = 0
useResizeObserver(inputEl, ([entry]) => {
  if (!entry.contentRect.width || entry.contentRect.width === inputWidth) return
  inputWidth = entry.contentRect.width
  autoResize(false)
})
function autoResize(animate = true) {
  const el = inputEl.value
  if (!el?.clientWidth) return
  const from = el.offsetHeight
  const top = el.scrollTop
  resetInputHeight()
  el.style.height = el.scrollHeight + 'px'
  const to = el.offsetHeight
  if (animate && from !== to && reducedMotion.value !== 'reduce') {
    resizeAnimation = el.animate([{ height: from + 'px' }, { height: to + 'px' }], {
      duration: parseFloat(getComputedStyle(el).getPropertyValue('--motion-fast')), easing: 'ease-out',
    })
  }
  el.scrollTop = top
}
function resetInputHeight() {
  resizeAnimation?.cancel()
  if (inputEl.value) inputEl.value.style.height = 'auto'
}

// 消息时间戳：当天显示 HH:MM，跨天显示 MM-DD HH:MM
function formatTime(iso) {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const pad = n => String(n).padStart(2, '0')
  const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`
  const now = new Date()
  const sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate()
  return sameDay ? hm : `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${hm}`
}

// 时间分隔条: 首条消息显示; 之后距上一条超过 10 分钟再显示当前时间
const TIME_SEPARATOR_GAP_MS = 10 * 60 * 1000
function shouldShowTimeSeparator(i) {
  if (i === 0) return true
  const prev = messages.value[i - 1]
  const curr = messages.value[i]
  if (!prev?.ts || !curr?.ts) return false
  return curr.ts - prev.ts > TIME_SEPARATOR_GAP_MS
}

// ── 监听会话切换，从 DB 加载历史 ─────────────────────────────────
watch(() => [chatStore.activeConversationId, chatStore.newConversationVersion], async ([newId, version], previous = []) => {
  const [oldId, oldVersion] = previous
  if (newId === oldId && version === oldVersion) return
  // The response handshake selects this very conversation in the sidebar.
  // It must not replace its own live placeholder with a history reload.
  if (currentAbort && newId === conversationId.value && version === oldVersion) return
  jumpToLatest()
  picker.value?.close()
  isOverDropZone.value = false
  removeImage()
  resetInputHeight()
  const load = ++conversationLoad
  currentAbort?.abort()
  currentAbort = null
  currentStreamId = null
  stopRequested = false
  sending.value = false
  connectionState.value = ''
  conversationId.value = newId
  knowledgeScope.value = { mode: 'auto' }
  if (!newId && typeof route.query.askKb === 'string') {
    knowledgeScope.value = { mode: 'selected', base_id: route.query.askKb }
    void router.replace({ name: 'Chat' })
  }
  historyLoading.value = !!newId
  generatedFiles.value = []
  previewArtifact.value = null
  sourcePreview.value = null
  factDraft.value = null
  sourceTrigger = null
  artifactError.value = ''
  void loadFiles(newId)
  messages.value = []
  ctxRingOpen.value = false
  input.value = ''
  // 切换会话 → 清空上一会话的任务面板（否则面板残留 pin 在右边）
  taskPanel.value = emptyTaskPanel()
  runStartedAt.value = 0
  runFinishedAt.value = 0

  if (newId) {
    try {
      const res = await api.get(`/chat/conversations/${newId}/history`)
      if (load !== conversationLoad) return
      // 历史消息 meta 中持久化了 sources 和 steps，重载时还原引用块 + 思考过程
      const lastUser = (res.messages || []).findLast(m => m.role === 'user')
      knowledgeScope.value = lastUser?.meta?.knowledge_scope || { mode: 'auto' }
      selectedAgentId.value = lastUser?.meta?.agent_id || ''
      if (lastUser?.meta?.agent_id) deepResearch.value = agentOptions.value.find(a => a.id === lastUser.meta.agent_id)?.mode === 'deepagents'
      messages.value = (res.messages || []).map(m => ({
        messageId: m.id,
        role: m.role,
        content: m.content,
        image: m.image || null,
        sources: m.meta?.sources || [],
        skills: m.meta?.skills || [],
        deepResearch: !!m.meta?.deep_research,
        meta: (m.meta?.agent_mode || m.meta?.intent || m.meta?.model_name || m.meta?.run_id || m.meta?.trace_id || m.meta?.token_usage || m.meta?.skills?.length) ? {
          agentMode: m.meta?.agent_mode || '',
          intent: m.meta?.intent || '',
          modelName: m.meta?.model_name || '',
          runId: m.meta?.run_id || '',
          traceId: m.meta?.trace_id || '',
          streamId: m.meta?.stream_id || '',
          tokenUsage: m.meta?.token_usage || {},
          contextUsage: m.meta?.context_usage || {},
          skillNames: (m.meta?.skills || []).map(skill => skill.name),
        } : null,
        traceEvents: [],
        steps: m.meta?.steps || [],
        stepsExpanded: false,
        stepsLoading: false,
        progressSummaries: m.meta?.progress_summaries || [],
        // 中间产出（检索片段/工具结果/思维链）+ 多智能体子任务产出总结，历史回放
        artifacts: (m.meta?.artifacts || []).concat(
          (m.meta?.worker_outputs || []).map((wo, wi) => ({
            id: `worker-${wo.task_id || wi}`,
            kind: 'worker',
            stage: 'synthesize',
            title: `子任务 ${wo.task_id || wi}（${wo.worker || 'worker'}）完成`,
            content: wo.summary || summarizeWorkerOutput(wo.content),
            streaming: false,
          }))
        ),
        // 有序执行时间线：DeepAgents 以 artifacts 为链路主干；单 Agent 以 steps 为骨架
        workItems: buildHistoryWorkItems(m),
        time: formatTime(m.created_at),
        ts: m.created_at ? Date.parse(m.created_at) : null,
        uid: nextMsgUid(),
      }))
      try {
        const traceData = await api.get(`/chat/conversations/${newId}/traces`)
        if (load !== conversationLoad) return
        const traces = new Map((traceData.traces || []).map(trace => [trace.id, trace]))
        messages.value = messages.value.map(message => {
          const trace = traces.get(message.meta?.traceId)
          if (!trace) return message
          return {
            ...message,
            traceEvents: trace.events || [],
            meta: { ...(message.meta || {}), tokenUsage: trace.token_usage || {}, contextUsage: trace.context_usage || message.meta?.contextUsage || {} },
          }
        })
      } catch { /* 旧记录或已清理的 trace 保持原进度视图 */ }
      // 上下文窗口状态（可压缩量）来自后端，不用前端消息条数猜
      void refreshContextState(newId)
      try {
        const runData = await api.get(`/chat/conversations/${newId}/runs`)
        if (load !== conversationLoad) return
        const latestRun = runData.runs?.find(run => run.id === latestAssistant.value?.meta?.runId)
        if (latestRun?.tasks?.length) {
          taskPanel.value = {
            run_id: latestRun.id,
            status: latestRun.status,
            todosExpanded: true,
            agentsExpanded: true,
            tasks: latestRun.tasks.map(task => taskFromRun(task, latestRun.agent_runs)),
          }
        }
      } catch { /* 旧会话可能没有 Run，保持无面板 */ }
      if (load !== conversationLoad) return
      try {
        const { stream } = await api.get(`/chat/conversations/${newId}/stream`)
        if (load !== conversationLoad) return
        if (stream?.status === 'cancelled') {
          const last = messages.value.at(-1)
          if (last?.role === 'user') {
            last.cancelled = true
            messages.value.push({ role: 'assistant', content: '', stopped: true, stepsLoading: false, uid: nextMsgUid(), meta: { streamId: stream.id } })
          }
        } else if (stream && ['running', 'cancel_requested', 'interrupted'].includes(stream.status)) {
          void send({ attach: stream })
        } else if (stream?.status === 'completed' && !messages.value.some(m => m.meta?.streamId === stream.id)) {
          // Completion can race the history request. Replay its journal once.
          void send({ attach: stream })
        }
      } catch { /* History remains available if execution discovery is unavailable. */ }
    } catch { /* 保留会话选择，允许刷新重试 */ }
    finally { if (load === conversationLoad) historyLoading.value = false }
  }
  nextTick(() => {
    if (load === conversationLoad && !document.querySelector('dialog[open], [aria-modal="true"]')) inputEl.value?.focus({ preventScroll: true })
  })
}, { immediate: true })

function updatePicker(event) {
  if (!sending.value && !historyLoading.value && !event.isComposing) picker.value?.update(event.target)
}
function onComposerKey(event) {
  picker.value?.keydown(event)
  if (event.key === 'Enter' && !event.defaultPrevented) onMessageEnter(event)
}
function chooseContext(item, length) {
  const end = inputEl.value.selectionStart
  const start = end - length
  let insert = ''
  if (item.kind === 'base' || item.kind === 'file') {
    knowledgeScope.value = item.kind === 'base' ? { mode: 'selected', base_id: item.id }
      : { mode: 'selected', base_id: item.baseId, file_id: item.id }
  } else if (item.kind === 'memory') insert = item.name + '\n'
  else if (item.kind === 'research' && !deepResearch.value) toggleDeepResearch()
  else if (item.kind === 'compact') insert = '/compact '
  else if (item.kind === 'skill' && !selectedSkillIds.value.includes(item.id)) {
    if (selectedSkillIds.value.length >= maxSelectedSkills.value) {
      notify('已达到本次对话的技能上限。', 'info')
      return
    }
    toggleSkill(item)
  }
  input.value = input.value.slice(0, start) + insert + input.value.slice(end)
  nextTick(() => {
    autoResize()
    inputEl.value?.focus()
    inputEl.value?.setSelectionRange(start + insert.length, start + insert.length)
  })
}

function onMessageEnter(event) {
  if (event.isComposing || event.keyCode === 229 || event.shiftKey || event.altKey) return
  const modifier = localStorage.getItem('easyrag.sendKey') === 'modifier'
  if (modifier !== (event.ctrlKey || event.metaKey)) return
  event.preventDefault()
  send()
}

async function send(options = {}) {
  const attachedStream = options?.attach || null
  if (sending.value || (!attachedStream && (readingImage.value || historyLoading.value))) return
  if (chatStore.activeConversation?.archived_at) return
  const resumeCheckpoint = options?.resume === true || !!attachedStream
  // 斜杠命令：/compact [保留轮数] 压缩上下文窗口（不产生对话轮次、不走流式）
  const compactCommand = input.value.trim().match(/^\/compact(?:\s+(\d{1,2}))?$/i)
  if (!resumeCheckpoint && compactCommand) {
    const keepTurns = compactCommand[1] ? Number(compactCommand[1]) : null
    input.value = ''
    resetInputHeight()
    await runCompact(keepTurns)
    return
  }
  compactError.value = ''
  const lastMessage = messages.value[messages.value.length - 1]
  const resumeUser = resumeCheckpoint
    ? (lastMessage?.role === 'user' ? lastMessage : messages.value[messages.value.length - 2])
    : null
  const text = resumeCheckpoint ? (resumeUser?.content || '').trim() : input.value.trim()
  if (!text || (!resumeCheckpoint && !selectedModelId.value)) return
  if (!resumeCheckpoint && selectedAgentId.value && (!selectedAgent.value || !selectedAgent.value.enabled)) {
    agentLoadError.value = '所选智能体已移除或停用，请重新选择'
    return
  }
  const initialBounds = isHome.value ? composer.value?.getBoundingClientRect() : null
  if (!attachedStream) jumpToLatest()
  const requestWorkspaceId = conversationId.value ? null : chatStore.activeWorkspaceId
  const requestOwner = chatStore.owner
  const jobTitle = (deepResearch.value ? '深度研究' : '智能对话') + ' · ' + (chatStore.activeConversation?.title || text.slice(0, 40))
  let agentJob
  if (chatStore.draft) chatStore.draft.has_content = true
  const requestSkills = resumeCheckpoint
    ? (resumeUser?.skills || [])
    : selectedSkills.value.map(skill => ({ id: skill.id, name: skill.name }))
  if (resumeCheckpoint) {
    if (lastMessage?.role === 'assistant') messages.value.pop()
  } else {
    input.value = ''
    resetInputHeight()
  }
  sending.value = true
  const controller = new AbortController()
  currentAbort = controller
  currentStreamId = attachedStream?.id || null
  stopRequested = attachedStream?.status === 'cancel_requested'
  connectionState.value = stopRequested ? '正在停止任务…' : ''

  if (!resumeCheckpoint) {
    const userTs = Date.now()
    messages.value.push({
      role: 'user',
      content: text,
      image: attachedImage.value || null,
      skills: requestSkills,
      deepResearch: deepResearch.value,
      time: formatTime(new Date(userTs).toISOString()),
      ts: userTs,
      uid: nextMsgUid(),
      enter: true, // 新消息进入动画（历史加载不带动画）
    })
  }
  // 先插入一条空的 assistant 消息, 流式 delta 逐步填充其 content
  // steps: 本轮思考过程（绑定在这条消息上，不会被下一轮覆盖）
  // 注意: assistant 的时间戳独立取"当前时刻"——不要复用 user 的 ts,
  // 否则同秒差值为 0, 分隔条条件 >10min 永不成立, 回复后就看不到新时间了。
  const asstTs = Date.now()
  messages.value.push({
    role: 'assistant',
    content: '',
    sources: [],
    meta: {
      modelName: selectedModel.value?.name || '',
      skillNames: requestSkills.map(skill => skill.name),
    },
    steps: [],
    stepsExpanded: false,
    stepsLoading: true,
    error: '',
    artifacts: [],
    workItems: [],
    progressSummaries: [],
    traceEvents: [],
    time: formatTime(new Date(asstTs).toISOString()),
    ts: asstTs,
    uid: nextMsgUid(),
    enter: true,
  })
  const msgIndex = messages.value.length - 1
  // 本轮占位消息的身份凭据：流式期间若用户切换会话，watch 会清空并重建
  // messages，msgIndex 随之失效——按索引写会污染别的会话的消息、甚至凭空
  // 造出无 role/content 的幽灵条目。之后所有写入前先确认占位仍在列表中。
  const asstUid = messages.value[msgIndex].uid
  animateFirstSend(initialBounds)

  let gotError = ''
  // 重置当前轮次的状态缓冲 + 任务面板
  statusSteps.value = []
  dismissedThisRun.value = false
  runStartedAt.value = Date.now()
  runFinishedAt.value = 0
  taskPanel.value = emptyTaskPanel()

  try {
    const streamUrl = resumeCheckpoint
      ? `/chat/conversations/${conversationId.value}/resume`
      : '/chat/stream'
    const requestBody = resumeCheckpoint ? {
      skill_ids: requestSkills.map(skill => skill.id),
      deep_research: !!resumeUser?.deepResearch,
    } : {
      query: text,
      conversation_id: conversationId.value,
      ...(conversationId.value ? {} : { workspace_id: requestWorkspaceId }),
      model_id: selectedModelId.value,
      agent_id: selectedAgentId.value || undefined,
      skill_ids: requestSkills.map(skill => skill.id),
      deep_research: deepResearch.value,
      knowledge_scope: knowledgeScope.value,
      image: attachedImage.value || undefined,
    }
    if (!resumeCheckpoint) removeImage()
    await api.streamChat(streamUrl, requestBody, (ev) => {
      // 占位消息已不在列表（会话已切换/历史已重载）→ 本轮事件全部丢弃
      if (currentAbort !== controller || !messages.value.some(x => x.uid === asstUid)) return
      if (agentJob?.state === 'running') {
        if (ev.type === 'done') taskCenter.finish(agentJob, 'done', '回答已生成')
        if (ev.type === 'cancelled') taskCenter.finish(agentJob, 'stopped', '已停止')
        if (ev.type === 'error') taskCenter.finish(agentJob, 'failed', '生成失败，请返回会话重试')
      }
      if (ev.type === 'conversation_id') {
        conversationId.value = ev.conversation_id
        const m = messages.value[msgIndex]
        messages.value[msgIndex] = {
          ...m,
          meta: {
            ...(m.meta || {}),
            agentMode: ev.agent_mode || m.meta?.agentMode || '',
            runId: ev.run_id || m.meta?.runId || '',
            modelName: ev.model_name || m.meta?.modelName || '',
            skillNames: (ev.skills || requestSkills).map(skill => skill.name),
          },
        }
        taskPanel.value.run_id = ev.run_id || ''
      } else if (ev.type === 'agent_event') {
        const tm = messages.value[msgIndex]
        const event = ev.event
        const file = event?.metadata?.artifact
        if (file?.kind === 'file' && file.id && !generatedFiles.value.some(a => a.id === file.id)) {
          generatedFiles.value.push(file)
          autoOpenStatusPanel(true)
        }
        if (event?.id) {
          const list = [...(tm.traceEvents || [])]
          const existing = list.findIndex(item => item.id === event.id)
          if (existing >= 0) list[existing] = event
          else list.push(event)
          messages.value[msgIndex] = { ...tm, traceEvents: list, meta: {
            ...(tm.meta || {}),
            ...(event.metadata?.token_usage ? { tokenUsage: event.metadata.token_usage } : {}),
            ...(event.metadata?.context_usage ? { contextUsage: event.metadata.context_usage } : {}),
          } }
          if (['task_start', 'spawn_start'].includes(event.metadata?.stage)) autoOpenStatusPanel(true)
        }
      } else if (ev.type === 'sub_tasks') {
        taskPanel.value = {
          ...taskPanel.value,
          run_id: ev.run_id || taskPanel.value.run_id || '',
          status: 'running',
          tasks: mergeTasks(taskPanel.value.tasks, ev.tasks),
        }
        autoOpenStatusPanel(taskPanel.value.tasks.length > 0)
      } else if (ev.type === 'tool_call') {
        const task = findTask(ev.task_id)
        if (task) task.tools.push(ev.detail)
      } else if (ev.type === 'progress_summary') {
        const pm = messages.value[msgIndex]
        const list = [...(pm.progressSummaries || [])]
        if (!ev.id || !list.some(item => item.id === ev.id)) {
          list.push({
            id: ev.id || `progress-${Date.now()}-${list.length}`,
            sequence: ev.sequence || list.length + 1,
            phase: ev.phase || 'info',
            status: ev.status || 'running',
            text: ev.text || '',
            created_at: ev.created_at || Date.now(),
          })
          messages.value[msgIndex] = { ...pm, progressSummaries: list }
        }
      } else if (ev.type === 'status') {
        // 状态事件：落到当前 assistant 消息的 steps（随消息保留）
        // _ts 记录到达时刻，WorkProgress 用它计算每步耗时与总耗时
        const st = { step: ev.step, detail: ev.detail, task_id: ev.task_id || '', sequence: ev.sequence, _ts: Date.now() }
        statusSteps.value.push(st)
        const m = messages.value[msgIndex]
        messages.value[msgIndex] = {
          ...m,
          steps: [...(m.steps || []), st],
          workItems: [...(m.workItems || []), { t: 'step', wid: `w${++_workWid}`, ...st }],
        }
        if (ev.step === 'task_started') {
          taskPanel.value.tasks = mergeTasks(taskPanel.value.tasks, [{ task_id: ev.task_id, goal: ev.detail }])
          setTaskStatus(ev.task_id, 'running')
          autoOpenStatusPanel(true)
        }
      } else if (ev.type === 'worker_output') {
        taskPanel.value.tasks = mergeTasks(taskPanel.value.tasks, [{ task_id: ev.task_id, worker_hint: ev.worker }])
        autoOpenStatusPanel(true)
        // 过程产出全文进入右侧工作台；主对话框只放一行总结性描述
        const task = findTask(ev.task_id)
        if (task) {
          task.output = ev.content || ''
          task.error = (ev.status === 'error' || ev.status === 'skipped')
            ? (ev.error || ev.content)
            : ''
          task.status = frontendTaskStatus(ev.status)
        }
        const wm = messages.value[msgIndex]
        const workerId = `worker-${ev.task_id}`
        if (wm && !(wm.artifacts || []).some(a => a.id === workerId)) {
          const workerArt = {
            id: workerId,
            kind: 'worker',
            stage: 'synthesize',
            title: `子任务 ${ev.task_id}（${ev.worker || 'worker'}）完成`,
            content: ev.summary || summarizeWorkerOutput(ev.content),
            streaming: false,
          }
          messages.value[msgIndex] = {
            ...wm,
            artifacts: [...(wm.artifacts || []), workerArt],
            workItems: [...(wm.workItems || []), { t: 'artifact', wid: `w${++_workWid}`, ...workerArt }],
          }
        }
      } else if (ev.type === 'artifact') {
        // 行动说明和工具观察保留顺序；同一摘要按 id 合并，即使中途穿插状态事件。
        const am = messages.value[msgIndex]
        // 回答正文流（kind=answer）：逐 token 追加进气泡 content 本身，
        // 与 done 的整段 delta（content: m.content || ev.content 兜底）衔接。
        if (ev.kind === 'answer' || (ev.stage === 'generate' && ev.stream_id === 'final-answer')) {
          const cm = messages.value[msgIndex]
          if (ev.streaming !== false && ev.content) {
            cm.content += ev.content
            messages.value[msgIndex] = { ...cm }
          }
          return
        }
        messages.value[msgIndex] = {
          ...am,
          ...appendWorkArtifact(am.artifacts || [], am.workItems || [], ev, `w${++_workWid}`),
        }
      } else if (ev.type === 'delta') {
        // 触发响应式更新: 替换数组元素
        const m = messages.value[msgIndex]
        m.content += ev.content
        messages.value[msgIndex] = { ...m }
      } else if (ev.type === 'done') {
        void loadFiles(conversationId.value)
        const m = messages.value[msgIndex]
        // 正文已逐 token 流过（kind=answer 流）→ 气泡内容即最终回答；
        // 未流过（无 on_artifact 的降级路径/旧缓存）→ 用 done 的整段兜底。
        // 已流正文与最终回答不一致（超限降级拼接）时以 done 为准覆盖。
        const streamed = !!(m.content && m.content.trim())
        const finalContent = (streamed && m.content === ev.content)
          ? m.content
          : (ev.content || m.content || '')
        messages.value[msgIndex] = {
          ...m,
          content: finalContent,
          messageId: ev.message_id || m.messageId,
          sources: ev.sources || [],
          meta: {
            intent: ev.intent,
            agentMode: ev.agent_mode || m.meta?.agentMode || '',
            elapsed: ev.elapsed_seconds,
            runId: ev.run_id || m.meta?.runId || '',
            traceId: ev.trace_id || m.meta?.traceId || '',
            streamId: ev.stream_id || m.meta?.streamId || '',
            tokenUsage: ev.token_usage || m.meta?.tokenUsage || {},
            contextUsage: ev.context_usage || m.meta?.contextUsage || {},
            modelName: ev.model_name || m.meta?.modelName || '',
            skillNames: (ev.skills || requestSkills).map(skill => skill.name),
          },
          // 优先保留客户端实时收到的 steps（带 _ts 可算耗时）；
          // done 携带的完整 steps 仅在流式中断时兜底补齐
          steps: (m.steps && m.steps.length) ? m.steps : (ev.steps || []),
          artifacts: (m.artifacts && m.artifacts.length) ? m.artifacts : (ev.artifacts || []),
          workItems: (m.workItems && m.workItems.length)
            ? m.workItems
            : (ev.artifacts || []).map((a, ai) => ({
                t: 'artifact',
                wid: `w${++_workWid}`,
                id: a.id || `done-art-${ai}`,
                kind: a.kind, stage: a.stage || '', title: a.title || '',
                content: a.content || '', streaming: false,
              })),
          progressSummaries: (m.progressSummaries && m.progressSummaries.length)
            ? m.progressSummaries
            : (ev.progress_summaries || []),
          stepsLoading: false,
        }
        taskPanel.value.status = taskPanel.value.tasks.some(t => t.status === 'error')
          ? 'failed'
          : 'completed'
        // DeepAgents 委派落库在流结束后才创建 run：done 携带 run_id 时回填面板/消息元数据
        if (ev.run_id) {
          taskPanel.value.run_id = ev.run_id
          const dm = messages.value[msgIndex]
          messages.value[msgIndex] = {
            ...dm,
            meta: { ...(dm.meta || {}), runId: ev.run_id },
          }
        }
      } else if (ev.type === 'cancelled') {
        const m = messages.value[msgIndex]
        messages.value[msgIndex] = { ...m, stopped: true, stepsLoading: false, recoverable: false }
        taskPanel.value.tasks = interruptTasks(taskPanel.value.tasks, true, '已停止')
        taskPanel.value.status = 'cancelled'
        connectionState.value = ''
      } else if (ev.type === 'error') {
        gotError = ev.detail || '生成失败'
        taskPanel.value.tasks = interruptTasks(taskPanel.value.tasks, false, gotError)
        const em = messages.value[msgIndex]
        messages.value[msgIndex] = { ...em, error: gotError, recoverable: !!ev.recoverable, stepsLoading: false }
        if (taskPanel.value.tasks.length) taskPanel.value.status = 'failed'
      }
    }, {
      signal: controller.signal,
      streamId: attachedStream?.id,
      onStream: ({ streamId, conversationId: id }) => {
        if (id) chatStore.registerConversation(id, requestWorkspaceId, requestOwner)
        agentJob = taskCenter?.agent(id || conversationId.value, streamId, jobTitle)
        if (currentAbort !== controller) return
        currentStreamId = streamId
        const message = messages.value[msgIndex]
        if (message?.uid === asstUid) message.meta = { ...message.meta, streamId }
        if (id) {
          conversationId.value = id
          chatStore.selectConversation(id)
        }
        if (stopRequested && streamId) void stopGeneration()
      },
      onConnection: state => {
        if (currentAbort !== controller) return
        connectionState.value = state === 'reconnecting'
          ? (stopRequested ? '网络已断开，重连后将提交取消请求…' : '连接已断开，正在重连；任务仍在后台运行…')
          : (stopRequested ? '正在停止任务…' : '')
      },
    })
    if (currentAbort !== controller) return

    if (gotError) {
      const m = messages.value[msgIndex]
      if (m && m.uid === asstUid) {
        messages.value[msgIndex] = { ...m, content: m.content || `❌ ${gotError}`, stepsLoading: false, error: gotError }
      }
    }
    // 刷新侧边栏列表
    await chatStore.refreshAfterSend(conversationId.value)
    // 本轮结束后自动摘要可能已折叠历史 → 同步可压缩量（提示条的显示依据）
    void refreshContextState()
  } catch (e) {
    const m = messages.value[msgIndex]
    if (currentAbort !== controller) return
    // An aborted reader detached from this view; it says nothing about server cancellation.
    const aborted = e && (e.name === 'AbortError' || /abort/i.test(String(e.message || '')))
    if (m && m.uid === asstUid) {
      taskPanel.value.tasks = interruptTasks(taskPanel.value.tasks, aborted, aborted ? '已停止' : e.message)
      messages.value[msgIndex] = {
        ...m,
        content: aborted ? (m.content || '') : (m.content || `❌ 请求失败: ${e.message}`),
        stopped: undefined,
        stepsLoading: false,
        error: aborted ? undefined : e.message,
        recoverable: aborted ? undefined : true,
      }
    }
  } finally {
    if (currentAbort !== controller) return
    connectionState.value = ''
    sending.value = false
    runFinishedAt.value = Date.now()
    if (currentAbort) { currentAbort = null }
  }
}

// Cancel the execution explicitly and keep reading until the server acknowledges it.
async function stopGeneration() {
  stopRequested = true
  connectionState.value = '正在停止任务…'
  const id = currentStreamId
  const controller = currentAbort
  if (!id) return // The response handshake will deliver the durable execution ID.
  try {
    await api.post(`/chat/streams/${id}/cancel`)
  } catch (error) {
    if (currentAbort !== controller) return
    connectionState.value = '取消请求尚未送达，连接恢复后会重试…'
    // The read loop retries separately; a connected but lossy cancel request also retries.
    window.setTimeout(() => {
      if (currentAbort === controller && sending.value && stopRequested) void stopGeneration()
    }, 1500)
  }
}

// ── /compact：压缩上下文窗口 ──────────────────────────────────────────────
// 把保留窗口之外的历史折叠进会话摘要（后端 conversations.summary +
// last_summarized_message_id 水位），之后每一轮只注入「摘要 + 最近若干轮」。
const compacting = ref(false)
const compactError = ref('')
// 后端给的真实状态：可压缩条数、已折叠条数、保留窗口。
// 不能用前端 messages.length 猜——自动摘要可能早已把更早的历史折叠完，
// 那种情况下"历史很长"但可压缩量是 0（会显示成自相矛盾的提示）。
const contextState = ref({ compactable: 0, folded_messages: 0, message_count: 0, kept_window: 20 })

async function refreshContextState(forConversation = conversationId.value) {
  if (!forConversation) {
    contextState.value = { compactable: 0, folded_messages: 0, message_count: 0, kept_window: 20 }
    return
  }
  try {
    const res = await api.get(`/chat/conversations/${forConversation}/context`)
    if (forConversation !== conversationId.value) return // 已切走，丢弃过期响应
    contextState.value = {
      compactable: res.compactable || 0,
      folded_messages: res.folded_messages || 0,
      message_count: res.message_count || 0,
      kept_window: res.kept_window || 20,
      has_summary: !!res.has_summary,
    }
  } catch { /* 状态拿不到就不提示，不打扰用户 */ }
}

async function runCompact(keepTurns = null) {
  if (compacting.value) return
  if (sending.value) {
    compactError.value = '正在生成回复，请等本轮结束后再压缩上下文。'
    return
  }
  if (!conversationId.value) {
    compactError.value = '当前还没有对话内容，先聊几轮再压缩上下文。'
    return
  }
  compacting.value = true
  compactError.value = ''
  try {
    const query = keepTurns ? `?keep_turns=${keepTurns}` : ''
    const res = await api.post(`/chat/conversations/${conversationId.value}/compact${query}`)
    const ts = Date.now()
    if (res.compacted) {
      messages.value.push({
        role: 'compact',
        content: res.summary || '',
        stats: {
          newlyFolded: res.newly_folded || 0,
          folded: res.folded_messages || 0,
          kept: res.kept_messages || 0,
          complete: res.complete !== false,
          tokensBefore: res.tokens_before || 0,
          tokensAfter: res.tokens_after || 0,
          keepTurns: res.keep_turns,
        },
        time: formatTime(new Date(ts).toISOString()),
        ts,
        uid: nextMsgUid(),
        enter: true,
      })
    } else {
      // 后端给的是事实描述（例如"自动摘要已覆盖更早历史"），原样呈现
      compactError.value = res.message || '当前无需压缩上下文。'
    }
    await refreshContextState()
    await chatStore.refreshAfterSend(conversationId.value)
  } catch (e) {
    compactError.value = e?.response?.data?.detail || e?.message || '压缩上下文失败'
  } finally {
    compacting.value = false
    nextTick(() => inputEl.value?.focus())
  }
}

// 只有后端确认"有可折叠的历史"时才提示，避免出现"历史较长却无需压缩"的矛盾
const showCompactHint = computed(
  () => contextState.value.compactable > 0 && !compacting.value
)

onActivated(async () => {
  consumeQuestion()
  await loadAgents()
  const handled = await consumeAgentRoute()
  if (!handled) void loadModels()
  nextTick(() => { if (following.value) inputEl.value?.focus({ preventScroll: true }) })
})

onMounted(() => {
  consumeQuestion()
  loadModels()
  loadSkills()
  document.addEventListener('click', closeModelMenuOnOutsideClick)
})

onUnmounted(() => {
  ++conversationLoad
  imageReader?.abort()
  currentAbort?.abort()
  currentAbort = null
  document.removeEventListener('click', closeModelMenuOnOutsideClick)
  stopTaskPanelResize()
  if (copyFeedbackTimer) window.clearTimeout(copyFeedbackTimer)
})
</script>

<style src="../styles/conversation.css"></style>
<style scoped>
@media (hover: none) { .message-actions:has(.source-jump) { opacity: 1; } }
.session-agent-picker { margin-right: auto; min-width: 0; display: flex; align-items: center; gap: 7px; color: var(--gray-600); font-size: 12px; }
.session-agent-picker select { max-width: 210px; min-width: 0; border: 0; border-radius: 5px; background: transparent; color: var(--gray-700); padding: 4px 3px; font-size: 12px; }
.session-agent-picker a { display: inline-flex; padding: 5px; color: var(--gray-400); }
.session-agent-picker a:hover { color: var(--main-700); }
.session-agent-error { margin: 0 10px; font-size: 11px; color: var(--color-error-700); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
@media (max-width: 600px) { .session-agent-picker select { max-width: 145px; } .session-agent-error { display: none; } }
.download-artifact { display:flex; align-items:center; gap:10px; padding:12px; margin-top:8px; border:1px solid var(--border-color); border-radius:12px; background:var(--bg-secondary); }
.download-artifact > div { flex:1; min-width:0; }
.download-artifact strong { display:block; font-size:13px; overflow-wrap:anywhere; }
.download-artifact small { display:block; margin-top:5px; color:var(--gray-500); }
.download-artifact button { flex-shrink:0; border:1px solid var(--gray-200); border-radius:8px; padding:5px 9px; background:transparent; color:inherit; cursor:pointer; }
.download-artifact button:disabled { opacity:.5; cursor:wait; }
</style>
