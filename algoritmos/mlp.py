"""MLP treinado do zero no small NORB, usando apenas PyTorch e Matplotlib.

Os 6 arquivos .mat (já descompactados) devem estar na pasta PASTA.
"""
import matplotlib.pyplot as plt
import torch
from torch import nn

PASTA = r"H:\Download_H\Trabalho_2"
TREINO = PASTA + "/smallnorb-5x46789x9x18x6x2x96x96-training"
TESTE = PASTA + "/smallnorb-5x01235x9x18x6x2x96x96-testing"
CLASSES = ["animal", "humano", "avião", "caminhão", "carro"]
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

EPOCAS, LOTE, TAXA, LADO = 70, 128, 1e-3, 48
CAMADAS_OCULTAS = [512, 256, 128]
BATCHNORM = True
RELU = True
DROPOUT, TAXA_DROPOUT = True, 0.4


def ler_matriz(caminho):
    """Lê o formato 'binary matrix' do NORB."""
    with open(caminho, "rb") as arquivo:
        tamanho = arquivo.seek(0, 2)  # vai ao fim para saber o tamanho
        arquivo.seek(0)
        conteudo = bytearray(tamanho)
        arquivo.readinto(conteudo)    # lê sem criar uma cópia extra
    magico, ndim = torch.frombuffer(conteudo, dtype=torch.int32, count=2).tolist()
    n = max(ndim, 3)
    dims = torch.frombuffer(conteudo, dtype=torch.int32, count=n, offset=8).tolist()
    tipo = {0x1E3D4C55: torch.uint8, 0x1E3D4C54: torch.int32}[magico]
    return torch.frombuffer(conteudo, dtype=tipo, offset=8 + 4 * n).reshape(dims[:ndim])


def carregar_imagens(prefixo):
    bruto = ler_matriz(prefixo + "-dat.mat")
    x = torch.empty(len(bruto), 2 * LADO * LADO)  # reserva o resultado
    for i in range(0, len(bruto), 1000):
        parte = bruto[i:i + 1000].float() / 255
        x[i:i + 1000] = nn.functional.adaptive_avg_pool2d(parte, LADO).flatten(1)
    return x


def criar_mlp():
    camadas, entrada = [], 2 * LADO * LADO
    for saida in CAMADAS_OCULTAS:
        camada = [nn.Linear(entrada, saida)]
        if BATCHNORM:
            camada.append(nn.BatchNorm1d(saida))
        if RELU:
            camada.append(nn.ReLU())
        if DROPOUT:
            camada.append(nn.Dropout(TAXA_DROPOUT))
        camadas.extend(camada)
        entrada = saida
    camadas.append(nn.Linear(entrada, len(CLASSES)))
    return nn.Sequential(*camadas).to(DISPOSITIVO)


def executar_epoca(modelo, x, y, otimizador=None):
    """Treina se houver otimizador; caso contrário, apenas avalia."""
    modelo.train(otimizador is not None)
    ordem = torch.randperm(len(y)) if otimizador else torch.arange(len(y))
    perda_total, previsoes = 0.0, []
    with torch.set_grad_enabled(otimizador is not None):
        for indices in ordem.split(LOTE):
            entrada, alvo = x[indices].to(DISPOSITIVO), y[indices].to(DISPOSITIVO)
            logits = modelo(entrada)
            perda = nn.functional.cross_entropy(logits, alvo)
            if otimizador:
                otimizador.zero_grad()
                perda.backward()
                otimizador.step()
            perda_total += perda.item() * len(indices)
            previsoes.append(logits.argmax(1).cpu())
    previstos = torch.cat(previsoes)
    acuracia = (previstos == y[ordem]).float().mean().item()
    return perda_total / len(y), acuracia, previstos


def main():
    torch.manual_seed(42)

    x = carregar_imagens(TREINO)
    y = ler_matriz(TREINO + "-cat.mat").long()
    instancia = ler_matriz(TREINO + "-info.mat")[:, 0]
    x_teste = carregar_imagens(TESTE)
    y_teste = ler_matriz(TESTE + "-cat.mat").long()

    # validação: a instância 9 de cada categoria fica fora do treino
    validacao = instancia == 9
    x_tr, y_tr = x[~validacao], y[~validacao]
    x_val, y_val = x[validacao], y[validacao]

    # normalização calculada somente com o treino
    media, desvio = x_tr.mean(), x_tr.std()
    del x  # já foi dividido em treino e validação
    for t in (x_tr, x_val, x_teste):
        t.sub_(media).div_(desvio)  # altera o próprio tensor, sem copiar

    modelo = criar_mlp()
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=TAXA, weight_decay=1e-4)
    agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, EPOCAS)

    perdas, acuracias, melhor = [], [], -1.0
    for epoca in range(1, EPOCAS + 1):
        perda_tr, acc_tr, _ = executar_epoca(modelo, x_tr, y_tr, otimizador)
        perda_val, acc_val, _ = executar_epoca(modelo, x_val, y_val)
        agendador.step()
        perdas.append((perda_tr, perda_val))
        acuracias.append((acc_tr, acc_val))
        print(f"Época {epoca:3d} | treino {perda_tr:.4f} / {acc_tr:.2%} "
              f"| validação {perda_val:.4f} / {acc_val:.2%}")
        if acc_val > melhor:
            melhor = acc_val
            torch.save(modelo.state_dict(), "melhor_modelo.pt")

    # teste: uma única vez, com o melhor modelo da validação
    modelo.load_state_dict(torch.load("melhor_modelo.pt", map_location=DISPOSITIVO))
    perda, acuracia, previstos = executar_epoca(modelo, x_teste, y_teste)
    print(f"\nTeste: perda {perda:.4f} | acurácia {acuracia:.2%}")

    # matriz de confusão: linhas = classe real, colunas = classe prevista
    n = len(CLASSES)
    matriz = torch.bincount(y_teste * n + previstos, minlength=n * n).reshape(n, n)
    for i, nome in enumerate(CLASSES):
        print(f"{nome}: {matriz[i].tolist()}")

    figura, eixos = plt.subplots(1, 2, figsize=(12, 4))
    for eixo, valores, titulo in zip(eixos, (perdas, acuracias), ("Perda", "Acurácia")):
        eixo.plot(range(1, EPOCAS + 1), valores, label=["treino", "validação"])
        eixo.set(title=f"{titulo} por época", xlabel="Época", ylabel=titulo)
        eixo.legend()
    figura.tight_layout()
    figura.savefig("curvas.png", dpi=150)
    figura.suptitle(f"Camadas ocultas:{CAMADAS_OCULTAS} | Taxa:{TAXA} | Épocas:{EPOCAS} | BatchNorm:{BATCHNORM} | ReLU:{RELU} | Dropout:{DROPOUT} - {TAXA_DROPOUT}")
    figura.tight_layout()
    figura.savefig("curvas.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
