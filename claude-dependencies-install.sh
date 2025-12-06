#!/usr/bin/env bash

# Claude Code 依赖环境安装脚本
# 安装 Node.js、Git、Claude Code
# 版本: 2.0.0
# 作者: VisionCoder Team

# 注意：此脚本仅安装依赖，不包含配置功能
# 安装完成后请使用配置脚本设置 API Key

set -euo pipefail

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# 常量定义
NODE_REQUIRED_VERSION="18"
NODE_INSTALL_VERSION="22"
NVM_VERSION="v0.40.3"
CLAUDE_CODE_PKG_NAME="@anthropic-ai/claude-code"

# 环境变量标记
ENV_UPDATED=false

# 日志函数
log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 网络连通性检查
check_network_connectivity() {
    log_info "检查网络连通性..."
    
    # 检查npm仓库连通性
    if ! curl -s --connect-timeout 10 https://registry.npmjs.org/ > /dev/null; then
        log_error "无法访问 npm 仓库，请检查网络连接"
        log_info "建议："
        log_info "1. 检查网络连接"
        log_info "2. 使用科学上网工具"
        log_info "3. 稍后重试安装"
        return 1
    fi
    
    log_success "网络连通性检查通过"
    return 0
}

# 显示欢迎信息
show_welcome() {
    echo -e "${GREEN}"
    echo "=========================================="
    echo "  Claude Code 依赖环境安装脚本"
    echo "=========================================="
    echo -e "${NC}"
    echo "此脚本将帮助您安装："
    echo "1. Node.js (≥v18)"
    echo "2. Git"
    echo "3. Claude Code"
    echo ""
    echo "⚠️  注意：此脚本仅安装依赖，不包含 API 配置"
    echo "安装完成后请使用环境配置脚本设置 API Key"
    echo ""
    echo -e "${YELLOW}🌐 网络提醒：${NC}"
    echo "本安装脚本需要从国外服务器下载安装包"
    echo "如遇下载超时或连接失败，建议："
    echo "• 使用科学上网工具"
    echo "• 或稍后重试安装脚本"
    echo ""
    echo -e "${CYAN}📚 需要帮助？访问我们的文档：${NC}"
    echo -e "${YELLOW}• 详细文档: https://coder.visioncoder.cn/docx${NC}"
    echo -e "${YELLOW}• 常见问题: https://coder.visioncoder.cn/start${NC}"
    echo -e "${YELLOW}• 使用手册: https://coder.visioncoder.cn/manual${NC}"
    echo ""
}

# 检测操作系统
detect_os() {
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"
    elif [[ "$OSTYPE" == "linux-gnu"* ]] || [[ "$OSTYPE" == "linux"* ]]; then
        echo "linux"
    else
        echo "unknown"
    fi
}

# 版本比较函数
version_ge() {
    printf \"%s\\n%s\\n\" "$2" "$1" | sort -V -C 2>/dev/null
}

# 自动写入环境变量到 shell 配置文件
add_to_shell_config() {
    local export_line="$1"
    local description="$2"
    
    # 验证 export_line 不为空
    if [[ -z "$export_line" ]]; then
        log_warning "跳过写入空的环境变量"
        return 1
    fi
    
    # 如果是 PATH 导出，验证路径有效性
    if [[ "$export_line" =~ export[[:space:]]+PATH= ]]; then
        # 提取路径部分 (去掉 export PATH=" 和后面的内容)
        local path_value=$(echo "$export_line" | sed -n "s/.*export PATH=\"\([^:\"]*\).*/\1/p")
        # 如果路径不存在或为空，跳过
        if [[ -z "$path_value" ]] || [[ "$path_value" == "Unknown" ]] || [[ "$path_value" == "null" ]]; then
            log_warning "跳过写入无效的 PATH: $path_value"
            return 1
        fi
    fi
    
    local shell_configs=()
    
    # 检测所有可能的 shell 配置文件
    [[ -f "$HOME/.bashrc" ]] && shell_configs+=("$HOME/.bashrc")
    [[ -f "$HOME/.bash_profile" ]] && shell_configs+=("$HOME/.bash_profile")
    [[ -f "$HOME/.zshrc" ]] && shell_configs+=("$HOME/.zshrc")
    [[ -f "$HOME/.profile" ]] && shell_configs+=("$HOME/.profile")
    
    if [ ${#shell_configs[@]} -eq 0 ]; then
        log_warning "未找到 shell 配置文件，跳过自动配置"
        return 1
    fi
    
    for config in "${shell_configs[@]}"; do
        if ! grep -qF "$export_line" "$config" 2>/dev/null; then
            echo "" >> "$config"
            echo "# $description" >> "$config"
            echo "$export_line" >> "$config"
            log_success "已添加到: $config"
            ENV_UPDATED=true
        fi
    done
}

# 加载 nvm
load_nvm() {
    export NVM_DIR="$HOME/.nvm"
    [ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
    [ -s "$NVM_DIR/bash_completion" ] && \. "$NVM_DIR/bash_completion"
}

# 安装 nvm
install_nvm() {
    log_info "安装 nvm $NVM_VERSION..."
    
    # 下载并执行 nvm 安装脚本
    if curl -o- "https://raw.githubusercontent.com/nvm-sh/nvm/$NVM_VERSION/install.sh" | bash; then
        log_success "nvm 安装完成"
    else
        log_error "nvm 安装失败"
        return 1
    fi
    
    # 立即加载 nvm
    load_nvm
    
    # 确保 nvm 环境变量已写入 shell 配置文件（备份检查）
    local shell_configs=()
    [[ -f "$HOME/.bashrc" ]] && shell_configs+=("$HOME/.bashrc")
    [[ -f "$HOME/.bash_profile" ]] && shell_configs+=("$HOME/.bash_profile")
    [[ -f "$HOME/.zshrc" ]] && shell_configs+=("$HOME/.zshrc")
    [[ -f "$HOME/.profile" ]] && shell_configs+=("$HOME/.profile")
    
    for config in "${shell_configs[@]}"; do
        if ! grep -q "NVM_DIR" "$config" 2>/dev/null; then
            log_info "将 nvm 环境变量写入: $config"
            {
                echo ""
                echo "# nvm (Node Version Manager)"
                echo export NVM_DIR=\"\$HOME/.nvm\"
                echo \[ -s \"\$NVM_DIR/nvm.sh\" \] \&\& \\. \"\$NVM_DIR/nvm.sh\"
                echo \[ -s \"\$NVM_DIR/bash_completion\" \] \&\& \\. \"\$NVM_DIR/bash_completion\"
            } >> "$config"
            log_success "已添加 nvm 初始化脚本到: $config"
            ENV_UPDATED=true
        fi
    done
    
    # 验证 nvm 安装
    if command -v nvm &> /dev/null; then
        log_success "nvm 可用: $(nvm --version)"
        return 0
    else
        log_error "nvm 安装后无法使用"
        return 1
    fi
}

# 使用 nvm 安装 Node.js
install_node_with_nvm() {
    log_info "使用 nvm 安装 Node.js v$NODE_INSTALL_VERSION..."
    
    # 确保 nvm 已加载
    load_nvm
    
    if ! command -v nvm &> /dev/null; then
        log_error "nvm 未安装或未正确加载"
        return 1
    fi
    
    # 安装 Node.js
    if nvm install "$NODE_INSTALL_VERSION"; then
        nvm use "$NODE_INSTALL_VERSION"
        nvm alias default "$NODE_INSTALL_VERSION"
        log_success "Node.js v$NODE_INSTALL_VERSION 安装完成"
    else
        log_error "Node.js 安装失败"
        return 1
    fi
    
    # 验证安装
    if command -v node &> /dev/null; then
        local node_version=$(node -v)
        log_success "Node.js 版本: $node_version"
        
        if command -v npm &> /dev/null; then
            local npm_version=$(npm -v)
            log_success "npm 版本: $npm_version"
        fi
        
        return 0
    else
        log_error "Node.js 安装失败 - 命令不可用"
        return 1
    fi
}

# 检查并安装 Homebrew (macOS)
check_homebrew() {
    if command -v brew &> /dev/null; then
        log_success "检测到 Homebrew"
        return 0
    else
        log_info "未检测到 Homebrew"
        return 1
    fi
}

# 使用 Homebrew 安装 Node.js
install_node_with_brew() {
    log_info "使用 Homebrew 安装 Node.js..."
    
    if brew install node@22 || brew upgrade node@22; then
        log_success "Node.js 通过 Homebrew 安装完成"
        
        # 验证
        if command -v node &> /dev/null; then
            log_success "Node.js 版本: $(node -v)"
            log_success "npm 版本: $(npm -v)"
            return 0
        fi
    fi
    
    log_error "Homebrew 安装 Node.js 失败"
    return 1
}

# 检查并安装 Node.js
check_install_nodejs() {
    log_info "检查 Node.js 安装状态..."
    
    if command -v node &> /dev/null; then
        local current_version=$(node -v | sed "s/v//")
        local major_version=$(echo $current_version | cut -d. -f1)
        
        log_info "当前 Node.js 版本: v$current_version"
        
        if [ "$major_version" -ge "$NODE_REQUIRED_VERSION" ]; then
            log_success "Node.js 版本满足要求 (≥v$NODE_REQUIRED_VERSION)"
            # 检查 npm 是否可用
            if command -v npm &> /dev/null; then
                log_success "npm 已安装，版本: $(npm -v)"
                return 0
            else
                log_warning "Node.js 已安装但缺少 npm，需要重新安装"
            fi
        else
            log_warning "Node.js 版本过低 (v$current_version < v$NODE_REQUIRED_VERSION)，需要升级"
        fi
    else
        log_info "未检测到 Node.js，开始自动安装"
    fi
    
    install_nodejs
}

# 安装 Node.js
install_nodejs() {
    local os=$(detect_os)
    
    case $os in
        "macos")
            # macOS: 优先使用 brew（如果存在），否则使用 nvm
            if check_homebrew; then
                log_info "选择使用 Homebrew 安装 Node.js"
                if install_node_with_brew; then
                    return 0
                fi
                log_warning "Homebrew 安装失败，尝试使用 nvm"
            else
                log_info "未检测到 Homebrew，将使用 nvm 安装（更快速且无需 sudo）"
            fi
            
            # 使用 nvm 安装
            if ! command -v nvm &> /dev/null; then
                install_nvm || { log_error "nvm 安装失败"; exit 1; }
            fi
            install_node_with_nvm || { log_error "Node.js 安装失败"; exit 1; }
            ;;
            
        "linux")
            # Linux: 直接使用 nvm（避免权限问题）
            log_info "Linux 系统使用 nvm 安装 Node.js（避免权限问题）"
            
            if ! command -v nvm &> /dev/null; then
                install_nvm || { log_error "nvm 安装失败"; exit 1; }
            fi
            install_node_with_nvm || { log_error "Node.js 安装失败"; exit 1; }
            ;;
            
        *)
            log_error "不支持的操作系统，请手动安装 Node.js"
            exit 1
            ;;
    esac
}

# 检查并安装 Git
check_install_git() {
    log_info "检查 Git 安装状态..."
    
    if command -v git &> /dev/null; then
        log_success "Git 已安装，版本: $(git --version)"
        return 0
    fi
    
    log_info "未检测到 Git，开始自动安装..."
    install_git
}

# 安装 Git
install_git() {
    local os=$(detect_os)
    
    case $os in
        "macos")
            if check_homebrew; then
                log_info "使用 Homebrew 安装 Git..."
                brew install git
            else
                log_info "macOS 自带 Git，尝试激活..."
                xcode-select --install 2>/dev/null || true
            fi
            ;;
        "linux")
            log_info "安装 Git..."
            if command -v apt-get &> /dev/null; then
                sudo apt-get update
                sudo apt-get install -y git
            elif command -v yum &> /dev/null; then
                sudo yum install -y git
            elif command -v dnf &> /dev/null; then
                sudo dnf install -y git
            else
                log_error "不支持的 Linux 发行版"
                exit 1
            fi
            ;;
        *)
            log_error "不支持的操作系统，请手动安装 Git"
            exit 1
            ;;
    esac
    
    if command -v git &> /dev/null; then
        log_success "Git 安装完成，版本: $(git --version)"
    else
        log_error "Git 安装失败"
        exit 1
    fi
}

# 配置 npm 全局安装路径（避免权限问题）
setup_npm_global_path() {
    local npm_global_dir
    
    # 获取 npm 全局目录
    if command -v npm &> /dev/null; then
        npm_global_dir=$(npm config get prefix 2>/dev/null)
        
        # 验证获取结果
        if [[ -z "$npm_global_dir" ]] || [[ "$npm_global_dir" == "undefined" ]] || [[ "$npm_global_dir" == "null" ]]; then
            log_warning "无法获取 npm 全局目录，跳过配置"
            return 1
        fi
        
        # 如果是系统目录，配置用户级目录
        if [[ "$npm_global_dir" == "/usr"* ]] || [[ "$npm_global_dir" == "/opt"* ]]; then
            log_info "配置 npm 用户级全局目录..."
            npm_global_dir="$HOME/.npm-global"
            mkdir -p "$npm_global_dir"
            npm config set prefix "$npm_global_dir"
            
            # 仅写入配置文件，不修改当前 PATH
            if [[ -d "$npm_global_dir/bin" ]]; then
                add_to_shell_config "export PATH="\$HOME/.npm-global/bin:\$PATH"" "npm global bin directory"
                log_success "npm 全局目录设置为: $npm_global_dir"
            else
                log_warning "npm 全局目录 bin 不存在，跳过 PATH 配置"
            fi
        else
            log_info "npm 全局目录: $npm_global_dir"
        fi
    fi
}

# 检查并安装 Claude Code
check_install_claude_code() {
    log_info "检查 Claude Code 安装状态..."
    
    if command -v claude &> /dev/null; then
        local version=$(claude -version 2>/dev/null | head -1 || echo "unknown")
        log_success "Claude Code 已安装，版本: $version"
        return 0
    fi
    
    log_info "未检测到 Claude Code，开始自动安装..."
    install_claude_code
}

# 安装 Claude Code
install_claude_code() {
    log_info "安装 Claude Code..."
    
    # 检查 npm 是否可用
    if ! command -v npm &> /dev/null; then
        log_error "npm 命令不可用，无法安装 Claude Code"
        log_info "请确保 Node.js 和 npm 已正确安装"
        exit 1
    fi
    
    # 配置 npm 全局路径
    setup_npm_global_path
    
    log_info "使用 npm 全局安装 Claude Code..."
    
    # 安装 Claude Code
    if npm install -g "$CLAUDE_CODE_PKG_NAME"; then
        log_success "Claude Code 安装成功"
    else
        log_error "Claude Code 安装失败"
        log_info "请手动运行: npm install -g @anthropic-ai/claude-code"
        exit 1
    fi
    
    # 等待安装完成
    sleep 2
    
    # 刷新命令缓存
    hash -r 2>/dev/null || true
    
    # 获取 npm 全局 bin 目录（仅用于写入配置）
    local npm_bin_dir
    npm_bin_dir=$(npm bin -g 2>/dev/null || echo "")
    
    # 验证安装
    if command -v claude &> /dev/null; then
        local version=$(claude -version 2>/dev/null | head -1 || echo "unknown")
        log_success "Claude Code 安装完成，版本: $version"
        
        # 仅在目录有效时写入配置文件
        if [[ -n "$npm_bin_dir" ]] && [[ -d "$npm_bin_dir" ]] && [[ ! "$npm_bin_dir" == *".nvm"* ]]; then
            add_to_shell_config "export PATH="$npm_bin_dir:\$PATH"" "Claude Code CLI path"
        fi
        
        return 0
    else
        log_error "Claude Code 安装失败 - 命令不可用"
        log_info "可能的原因："
        log_info "1. npm 全局安装目录权限问题"
        log_info "2. PATH 环境变量未更新"
        log_info "3. 安装过程被中断"
        log_info ""
        log_info "请尝试："
        log_info "1. 重新运行此脚本"
        log_info "2. 或手动安装: npm install -g @anthropic-ai/claude-code"
        exit 1
    fi
}

# 显示环境变量重载提示
show_reload_prompt() {
    if [ "$ENV_UPDATED" = true ]; then
        echo ""
        echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo -e "${YELLOW}⚠️  重要：环境变量已更新${NC}"
        echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo ""
        echo -e "${CYAN}请执行以下命令使环境变量立即生效：${NC}"
        echo ""
        if [[ "$SHELL" == *"zsh"* ]]; then
            echo -e "${GREEN}  source ~/.zshrc${NC}"
        elif [[ "$SHELL" == *"bash"* ]]; then
            echo -e "${GREEN}  source ~/.bashrc${NC}"
        else
            echo -e "${GREEN}  source ~/.profile${NC}"
        fi
        echo ""
        echo -e "${CYAN}或者：${NC}"
        echo -e "${GREEN}  重启终端窗口${NC}"
        echo ""
        echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo ""
    fi
}

# 显示完成信息
show_completion() {
    echo ""
    echo -e "${GREEN}"
    echo "=========================================="
    echo "  依赖环境安装完成！"
    echo "=========================================="
    echo -e "${NC}"
    echo "已成功安装："
    echo "✅ Node.js: $(node --version 2>/dev/null || echo \"未安装\")"
    echo "✅ npm: $(npm --version 2>/dev/null || echo \"未安装\")"
    echo "✅ Git: $(git --version 2>/dev/null | head -1 || echo \"未安装\")"
    echo "✅ Claude Code: $(claude -version 2>/dev/null | head -1 || echo \"未安装\")"
    echo ""
    
    # 显示环境变量重载提示
    show_reload_prompt
    
    echo "🚀 下一步：使用环境配置脚本设置 API Key"
    echo "   ./scripts/claude-env-setup.sh"
    echo ""
    echo "💡 完整配置指南请访问："
    echo -e "${CYAN}   https://coder.visioncoder.cn/start${NC}"
    echo ""
    log_success "依赖环境安装完成！"
}

# 主函数
main() {
    show_welcome
    
    # 检测操作系统
    local os=$(detect_os)
    if [ "$os" == "unknown" ]; then
        log_error "不支持的操作系统"
        exit 1
    fi
    
    log_info "检测到操作系统: $os"
    
    # 检查网络连通性
    check_network_connectivity || log_warning "网络连通性检查失败，将尝试继续..."
    
    # 预检查需要安装的组件
    local need_nodejs=false
    local need_git=false
    local need_claude=false
    
    # 检查 Node.js
    if ! command -v node &> /dev/null; then
        need_nodejs=true
    else
        local current_version=$(node -v | sed "s/v//")
        local major_version=$(echo $current_version | cut -d. -f1)
        if [ "$major_version" -lt "$NODE_REQUIRED_VERSION" ]; then
            need_nodejs=true
        fi
    fi
    
    # 检查 Git
    if ! command -v git &> /dev/null; then
        need_git=true
    fi
    
    # 检查 Claude Code
    if ! command -v claude &> /dev/null; then
        need_claude=true
    fi
    
    # 显示需要安装的组件
    if [ "$need_nodejs" = true ] || [ "$need_git" = true ] || [ "$need_claude" = true ]; then
        echo ""
        echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo -e "${YELLOW}需要安装以下组件：${NC}"
        [ "$need_nodejs" = true ] && echo -e "${CYAN}  • Node.js v$NODE_INSTALL_VERSION (通过 nvm)${NC}"
        [ "$need_git" = true ] && echo -e "${CYAN}  • Git${NC}"
        [ "$need_claude" = true ] && echo -e "${CYAN}  • Claude Code${NC}"
        echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo ""
        
        if [ "$os" == "macos" ] && check_homebrew && [ "$need_nodejs" = true ]; then
            echo -e "${CYAN}检测到 Homebrew，Node.js 可以通过 Homebrew 安装（更快）${NC}"
            echo ""
        fi
        
        # 自动开始安装
        log_info "开始自动安装..."
        echo ""
    else
        log_success "所有依赖已安装，无需重复安装"
        show_completion
        exit 0
    fi
    
    # 主安装流程
    check_install_nodejs
    check_install_git
    check_install_claude_code
    
    # 测试 Claude Code
    if claude --help &> /dev/null; then
        log_success "Claude Code 功能测试通过"
    else
        log_warning "Claude Code 测试失败，请检查安装"
    fi
    
    show_completion
}

# 错误处理
trap 'log_error "脚本执行过程中发生错误，退出码: $?"' ERR

# 执行主函数
main "$@"