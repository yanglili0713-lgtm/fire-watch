class ApiError extends Error {
  constructor(status) {
    super('请求失败')
    this.status = status
  }
}

async function request(path, options) {
  const response = await fetch('/api/' + path, options)
  if (!response.ok) throw new ApiError(response.status)
  return response.json()
}

function send(path, body, method = 'POST') {
  return request(path, {method, body: JSON.stringify(body), headers: {'Content-Type': 'application/json'}})
}

function query(values) {
  return new URLSearchParams(Object.entries(values).filter(([, value]) => value))
}

function requestMessage(error, fallback) {
  const messages = {
    409: '当前已有视频任务，请等待任务结束后再试。',
    413: '文件超过上传大小限制。',
    415: '此文件无法读取，请更换有效格式。',
    503: '检测服务暂不可用，请稍后再试。'
  }
  return messages[error.status] || fallback
}

const ACTIVE_VIDEO = ['queued', 'running', 'stopping']
const IMAGES = ['jpg', 'jpeg', 'png', 'webp', 'bmp']
const VIDEOS = ['mp4', 'mov', 'webm', 'avi', 'mkv', 'm4v']
const FILE_GUIDE = {
  image: '一次可选 1–5 张，支持 JPG、PNG、WebP、BMP，每张不超过 10 MB。',
  video: '支持 MP4、MOV、WebM、AVI、MKV、M4V，最大 300 MB。'
}

const app = {
  data: () => ({
    tabs: ['监测概览', '图像检测', '视频分析', '实时监控', '告警记录'],
    descriptions: ['查看今日检测任务和待处理告警。', '上传图片，识别火焰、烟雾或场景类别。', '分析本地视频，查看当前任务的检测画面。', '接入摄像头或 RTSP 流，查看实时检测画面。', '按时间、类别和复核状态查询告警。'],
    tab: 0,
    service: 'checking',
    stats: {},
    counters: {images: '图像分析', video: '视频任务', alarms: '告警事件'},
    names: {fire: '火焰', smoke: '烟雾', clear: '正常', fire_smoke: '火焰与烟雾'},
    reviews: {pending: '待复核', confirmed: '已确认', dismissed: '已标记误报'},
    alertLabels: {NORMAL: '未发现火情', SUSPECTED: '疑似火情', CONFIRMED: '触发火情告警', RECOVERING: '正在复核恢复状态'},
    filters: {since: '', until: '', label: '', status: ''},
    alarms: [],
    alarmError: '',
    alarmRequest: 0,
    reviewBusy: '',
    records: [],
    recordsOpen: false,
    recordFilters: {since: '', until: '', label: ''},
    recordQuery: {},
    recordsLoading: false,
    recordsError: '',
    recordRequest: 0,
    files: [],
    inputs: [],
    imageResults: [],
    imageBusy: false,
    imageError: '',
    imageVersion: 0,
    task: 'detect',
    video: null,
    localVideo: '',
    videoDrag: false,
    imageDrag: false,
    fileGuide: FILE_GUIDE,
    source: 'camera',
    camera: 0,
    rtsp: '',
    mode: 'temporal',
    videoTab: null,
    videoId: '',
    videoStarting: false,
    videoRunning: false,
    stopBusy: false,
    hideFrames: false,
    videoPreview: '',
    videoStatus: null,
    videoCompletion: null,
    videoError: '',
    socket: null,
    pollTimer: null,
    timer: null
  }),
  computed: {
    videoHere() { return this.videoTab === this.tab },
    videoLocked() { return this.videoRunning || this.videoStarting },
    showSourceVideo() { return this.tab === 2 && this.localVideo && !this.hideFrames },
    visiblePreview() { return this.videoHere && this.videoRunning && !this.hideFrames ? this.videoPreview : '' },
    progressPercent() {
      const row = this.videoStatus
      return row && row.total ? Math.min(100, Math.floor(100 * row.frames / row.total)) : null
    }
  },
  mounted() {
    this.refresh()
    this.timer = setInterval(() => this.refresh(), 5000)
  },
  methods: {
    labelName(label) { return this.names[label] || '未识别' },
    percent(value) { return Number.isFinite(value) ? (value * 100).toFixed(1) + '%' : '—' },
    dateTime(value) { return value ? value.slice(0, 19).replace('T', ' ') : '—' },
    recordHeading(row) { return row.task === 'classify' ? '场景分类' : '目标检测' },
    recordSummary(row) {
      if (!row.rows.length) return row.task === 'detect' ? '未检出目标' : '无分类结果'
      if (row.task === 'classify') return this.labelName(row.rows[0].label)
      return '火焰 ' + row.counts.fire + ' · 烟雾 ' + row.counts.smoke
    },
    go(tab) {
      if (this.tab === tab) return
      this.tab = tab
      this.alarmRequest++
      this.alarms = []
      this.alarmError = ''
      this.recordsOpen = false
      this.videoPreview = ''
      this.clearImages()
      this.imageError = ''
      if (!this.videoLocked) {
        this.releaseVideoFile()
        this.videoTab = null
        this.videoCompletion = null
        this.videoError = ''
      }
      this.refresh()
    },
    refresh() {
      this.refreshStatus()
      if (this.tab === 0 || this.tab === 4) this.loadAlarms()
    },
    async refreshStatus() {
      try {
        const [health, stats] = await Promise.all([request('health'), request('statistics')])
        this.service = health.ready ? 'ready' : 'unavailable'
        this.stats = stats
      } catch {
        this.service = 'unavailable'
      }
    },
    async loadAlarms() {
      const tab = this.tab
      const id = ++this.alarmRequest
      try {
        const all = await request('alarms?' + query(tab === 4 ? this.filters : {}))
        if (id !== this.alarmRequest || tab !== this.tab) return
        this.alarmError = ''
        this.alarms = tab === 0 ? all.slice(0, 4) : all
      } catch {
        if (id === this.alarmRequest) this.alarmError = '暂时无法读取告警记录。'
      }
    },
    async review(event, status) {
      if (this.reviewBusy) return
      this.reviewBusy = event.id
      try {
        await send('alarms/' + event.id, {status}, 'PATCH')
        this.refresh()
      } catch {
        this.alarmError = '保存复核结果失败，请重试。'
      } finally {
        this.reviewBusy = ''
      }
    },
    openHistory() {
      this.recordsOpen = !this.recordsOpen
      if (this.recordsOpen) return this.loadRecords()
    },
    searchRecords() {
      const {since, until, label} = this.recordFilters
      if (since && until && since > until) {
        this.recordRequest++
        this.recordsLoading = false
        this.recordsError = '结束日期应等于或晚于起始日期。'
        return
      }
      this.recordQuery = {
        since: since ? since + 'T00:00:00.000' : '',
        until: until ? until + 'T23:59:59.999' : '',
        label
      }
      return this.loadRecords()
    },
    resetRecords() {
      this.recordFilters = {since: '', until: '', label: ''}
      return this.searchRecords()
    },
    async loadRecords() {
      const id = ++this.recordRequest
      this.recordsLoading = true
      this.recordsError = ''
      try {
        const data = await request('records?' + query(this.recordQuery))
        if (id === this.recordRequest) this.records = data
      } catch {
        if (id === this.recordRequest) this.recordsError = '暂时无法读取检测历史。'
      } finally {
        if (id === this.recordRequest) this.recordsLoading = false
      }
    },
    clearImages() {
      this.imageVersion++
      this.releaseImages()
      this.imageResults = []
      this.imageDrag = false
    },
    releaseImages() {
      this.inputs.forEach(url => URL.revokeObjectURL(url))
      this.inputs = []
      this.files = []
      if (this.$refs.imageInput) this.$refs.imageInput.value = ''
    },
    pickImages(event) {
      if (this.imageBusy) return
      const files = Array.from(event.target.files || event.dataTransfer.files)
      if (!files.length) return
      this.clearImages()
      this.imageError = ''
      if (files.length > 5 || files.some(file => file.size > 10 * 1024 * 1024 || !this.allowed(file, IMAGES))) {
        this.imageError = this.fileGuide.image
        return
      }
      this.files = files
      this.inputs = files.map(file => URL.createObjectURL(file))
    },
    allowed(file, extensions) {
      return extensions.includes(file.name.split('.').pop().toLowerCase())
    },
    async analyse() {
      if (this.imageBusy || !this.files.length) return
      const version = this.imageVersion
      const body = new FormData()
      this.files.forEach(file => body.append('files', file))
      this.imageBusy = true
      this.imageResults = []
      this.imageError = ''
      try {
        const results = await request(this.task + '/batch', {method: 'POST', body})
        if (version !== this.imageVersion) return
        this.releaseImages()
        this.imageResults = results.map(row => ({id: row.id, task: row.task, image: row.image, rows: row.rows}))
        if (this.recordsOpen) this.loadRecords()
      } catch (error) {
        if (version !== this.imageVersion) return
        this.releaseImages()
        this.imageError = requestMessage(error, '图片分析失败，请重新选择图片。')
      } finally {
        this.imageBusy = false
        this.refreshStatus()
      }
    },
    releaseVideoFile() {
      if (this.localVideo) URL.revokeObjectURL(this.localVideo)
      this.localVideo = ''
      this.video = null
      this.videoDrag = false
      if (this.$refs.videoInput) this.$refs.videoInput.value = ''
    },
    pickVideo(event) {
      if (this.videoLocked) return
      const files = Array.from(event.target.files || event.dataTransfer.files)
      if (!files.length) return
      this.releaseVideoFile()
      this.videoTab = 2
      this.videoCompletion = null
      this.videoPreview = ''
      this.videoError = ''
      this.hideFrames = false
      const file = files[0]
      if (files.length !== 1 || file.size > 300 * 1024 * 1024 || !this.allowed(file, VIDEOS)) {
        this.videoError = this.fileGuide.video
        return
      }
      this.video = file
      this.localVideo = URL.createObjectURL(file)
    },
    async begin() {
      if (this.videoLocked) return
      const tab = this.tab
      if (tab === 2 && !this.video) return
      this.videoTab = tab
      this.videoError = ''
      this.videoCompletion = null
      this.videoPreview = ''
      this.hideFrames = false
      const source = {mode: this.mode}
      this.videoStarting = true
      try {
        if (tab === 2) {
          const body = new FormData()
          body.append('file', this.video)
          source.file = (await request('video/upload', {method: 'POST', body})).file
        } else if (this.source === 'rtsp') {
          const address = this.rtsp.trim()
          if (!address.startsWith('rtsp://')) {
            this.videoError = '请输入以 rtsp:// 开头的地址。'
            return
          }
          source.rtsp = address
        } else {
          if (!Number.isInteger(this.camera) || this.camera < 0 || this.camera > 16) {
            this.videoError = '摄像头编号应为 0–16 的整数。'
            return
          }
          source.camera = this.camera
        }
        const {task_id: id} = await send('video/start', source)
        this.videoId = id
        this.videoRunning = true
        this.videoStatus = {status: 'queued', frames: 0}
        this.watchVideo(id)
      } catch (error) {
        this.videoError = requestMessage(error, '视频任务未能启动，请检查文件或视频源后重试。')
        this.releaseVideoFile()
      } finally {
        this.videoStarting = false
      }
    },
    watchVideo(id) {
      const endpoint = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/detection/' + id
      try {
        const ws = new WebSocket(endpoint)
        this.socket = ws
        ws.onmessage = event => {
          if (id !== this.videoId) return
          try {
            this.updateVideo(id, JSON.parse(event.data))
          } catch {
            ws.close()
          }
        }
        ws.onclose = () => {
          if (id === this.videoId) this.pollVideo(id)
        }
      } catch {
        this.pollVideo(id)
      }
    },
    async pollVideo(id) {
      if (id !== this.videoId) return
      try {
        const result = await request('video/status/' + id)
        this.updateVideo(id, result)
      } catch (error) {
        if (id !== this.videoId) return
        this.videoPreview = ''
        if (error.status === 404) {
          this.updateVideo(id, {status: 'interrupted'})
          return
        }
        this.videoError = '暂时无法取得视频进度，正在重连。'
      }
      if (id === this.videoId) this.pollTimer = setTimeout(() => this.pollVideo(id), 750)
    },
    updateVideo(id, row) {
      if (id !== this.videoId) return
      if (ACTIVE_VIDEO.includes(row.status)) {
        this.videoStatus = {
          status: row.status,
          frames: row.frames,
          total: row.total,
          counts: row.counts,
          alert: row.alert
        }
        this.videoError = ''
        if (this.videoHere && !this.hideFrames && row.preview) this.videoPreview = 'data:image/jpeg;base64,' + row.preview
        return
      }
      const tab = this.videoTab
      this.videoId = ''
      this.videoRunning = false
      this.stopBusy = false
      this.videoStatus = null
      this.videoPreview = ''
      this.hideFrames = false
      this.releaseVideoFile()
      clearTimeout(this.pollTimer)
      if (this.socket) {
        this.socket.onclose = null
        this.socket.close()
        this.socket = null
      }
      if (this.tab !== tab) {
        this.videoTab = null
      } else {
        this.videoCompletion = {
          status: row.status,
          result: tab === 2 ? row.result : null,
          frames: row.frames || 0
        }
        this.videoError = row.status === 'failed' || row.status === 'interrupted'
          ? '检测未完成，请检查视频文件或视频源后重新开始。'
          : ''
      }
      this.refresh()
    },
    async stop() {
      if (!this.videoId || this.stopBusy || this.hideFrames) return
      const id = this.videoId
      this.videoPreview = ''
      this.hideFrames = true
      this.releaseVideoFile()
      this.stopBusy = true
      try {
        await send('video/stop', {task_id: id})
      } catch {
        if (id === this.videoId) {
          this.hideFrames = false
          this.videoError = '暂时无法停止检测，请重试。'
        }
      } finally {
        this.stopBusy = false
      }
    }
  }
}

function mount() {
  if (!window.Vue) return
  if (Vue.createApp) Vue.createApp(app).mount('#app')
  else new Vue(app).$mount('#app')
}
mount()
