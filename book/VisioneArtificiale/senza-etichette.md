---
titolo_ricerca: "Apprendimento autosupervisionato per le immagini"
descrizione: "Come una rete impara a vedere senza etichette: due viste della
  stessa foto, DINO, il mascheramento dell'immagine e come si valuta il
  risultato."
---
# Imparare a vedere senza etichette

Le fotografie su cui AlexNet è stata addestrata nel 2012 erano un milione e
duecentomila, e ciascuna è stata guardata da una persona, che ha controllato se
l'immagine corrispondeva davvero al nome che le era stato assegnato. ImageNet è
stata costruita così, nel corso di anni, da decine di migliaia di persone
reclutate su piattaforme di micro-lavoro e pagate un tanto per immagine. Su
questo lavoro, che non si vede, poggia la {doc}`sezione sul transfer
learning </VisioneArtificiale/classificazione-transfer>`: quando scarichiamo
una rete «pre-addestrata», usiamo in realtà il tempo che quegli annotatori
hanno dedicato alle etichette.

Questo lavoro, però, non si può estendere quanto servirebbe, per due ragioni.
Ogni etichetta ha un costo, perché qualcuno deve scriverla a mano, una alla
volta; inoltre l'elenco delle categorie utili cambia da un settore all'altro,
e per moltissimi settori un elenco del genere non esiste affatto. Le immagini
*senza* etichetta, al contrario, sono praticamente infinite.

Da questo squilibrio nasce una domanda: è possibile insegnare a una rete a
descrivere bene un'immagine senza che nessuno le dica mai che cosa raffigura?
La descrizione di cui parliamo è la lista di numeri in cui la rete riassume
l'immagine, e si chiama **rappresentazione**: è il risultato che si vuole
ottenere. Due liste di numeri si possono confrontare fra loro, e una
rappresentazione è buona quando a due immagini simili assegna due liste
vicine. Su una rappresentazione di questo tipo si costruiscono poi gli altri
compiti, come riconoscere ciò che un'immagine contiene, cercare le immagini
simili o raggrupparle.

La risposta è sì, e per arrivarci si usano le trasformazioni delle immagini
con uno scopo diverso. Nella {doc}`sezione sulla data augmentation
</VisioneArtificiale/data-augmentation>` servivano a frenare la rete, cioè a
impedirle di imparare gli esempi a memoria; qui sono proprio le trasformazioni
a produrre la risposta giusta da cui la rete impara.

## Un compito la cui risposta è già nei dati

Nell'apprendimento supervisionato la rete impara da etichette scritte da
persone. Nell'apprendimento **auto-supervisionato** (*self-supervised
learning*), invece, la risposta giusta si ricava dai dati stessi. A questo
scopo si inventa un compito, detto **pretesto** (*pretext task*), la cui
soluzione si può calcolare senza che nessuno debba scriverla. [Il pretesto non
è lo scopo: contano le cose che il modello deve capire per
risolverlo]{.pt-matita}. Finito l'addestramento il pretesto si abbandona, e ciò
che il modello ha capito resta nell’**encoder**, cioè nella parte della rete
che trasforma l'immagine nella sua rappresentazione.

La stessa idea guida il pre-addestramento dei grandi modelli di linguaggio,
che sarà descritto nella
{doc}`sezione sui grandi modelli linguistici </Transformers/llm>`. Allo stesso
modo wav2vec 2.0 e HuBERT imparano la struttura del parlato da migliaia di ore
di registrazioni mai trascritte, come si vedrà nella
{doc}`sezione sull'audio senza etichette
</Audio/rappresentazioni-auto-supervisionate>`.

Per il testo un buon pretesto si trova subito: si copre una parola e si chiede
al modello di indovinarla, e la risposta giusta è la parola coperta.
Un'immagine, però, non è fatta di parole, e per i pixel un pretesto altrettanto
buono non è così immediato. I metodi proposti si dividono in due famiglie: la
prima rende il modello indifferente alle trasformazioni che non cambiano il
contenuto dell'immagine, la seconda gli chiede di ricostruire ciò che è stato
nascosto.

## Due viste della stessa foto

La prima famiglia è quella dei metodi **contrastivi** (*contrastive
learning*), chiamati così perché il modello impara per confronto: deve
avvicinare fra loro alcune descrizioni e, nello stesso tempo, allontanarne
altre. Si prende un'immagine e la si trasforma due volte, in modo casuale e
indipendente, ad esempio con due ritagli diversi, due variazioni di colore ed
eventualmente una sfocatura. Si ottengono così due **viste** della stessa
scena.

Al modello si chiede soltanto di dare alle due viste della stessa immagine
descrizioni simili fra loro, e diverse da quelle che dà alle viste di tutte le
altre immagini del batch, cioè del gruppo di esempi che si elaborano insieme.
La vista gemella, che è la risposta giusta, si chiama **positivo**; tutte le
altre, cioè le risposte sbagliate da cui la vista gemella va distinta, sono i
**negativi**.

Questo è il metodo di SimCLR {cite}`chen2020simple`, il lavoro che nel 2020 ha
mostrato che l'idea funziona senza bisogno di meccanismi aggiuntivi: bastano
un encoder comune, due trasformazioni scelte bene e batch abbastanza grandi
({numref}`fig-ritagli-gemelli`).

```{figure} ../figures/ritagli-gemelli.svg
:name: fig-ritagli-gemelli
:alt: Tre pannelli. A sinistra una fotografia stilizzata di un gatto su un muro, con due ritagli tratteggiati: uno inquadra il muso, l'altro la coda e un pezzo di muro. Al centro i due ritagli entrano nello stesso encoder. A destra una mappa di punti: i due punti dei ritagli gemelli sono vicini e cerchiati, gli altri punti, i negativi delle altre foto, stanno sparsi lontano.
:width: 100%

Due ritagli della stessa foto passano nello stesso encoder e devono finire
vicini sulla mappa; i ritagli delle altre foto, i negativi, vanno tenuti
lontani.
```

`````{tab} Elementare

Da una fotografia di un gatto su un muro ritaglia due pezzi grandi come un
francobollo: uno contiene il muso, l'altro la coda e un pezzo di muro. Fai lo
stesso con altre novantanove fotografie, e mescola sul tavolo tutti i duecento
ritagli. Lo scopo del gioco è ritrovare, per ogni ritaglio, il suo gemello,
cioè l'altro pezzo che viene dalla stessa foto. Tutti gli altri ritagli sono
rivali, compresi quelli che vengono da un'altra foto di gatto.

I duecento ritagli non si confrontano direttamente, a occhio e due alla volta.
Per ciascuno si scrive prima una scheda descrittiva, e il confronto si fa fra
le schede. Anzi, per giocare non si usa la scheda intera, ma un suo riassunto
di poche righe, e il punteggio si calcola sui riassunti. La scheda e il
riassunto li scrivono due parti della rete, una dopo l'altra.

Chi scrive i riassunti impara presto a lasciare fuori i dettagli che nel gioco
non servono, ad esempio il punto della foto da cui viene il ritaglio: il
gemello viene sempre da un punto diverso, quindi quel dettaglio non aiuta a
trovarlo. Per un'altra domanda, come «dov'è il gatto?», lo stesso dettaglio
servirebbe. Per questo, finita la partita, si tiene la scheda intera e si
butta il riassunto.

Resta da decidere quanto essere severi prima di dire «questi due si
somigliano». Se si è severi, contano soltanto le somiglianze quasi perfette, e
gli unici rivali che pesano sono i due o tre ritagli molto simili a quello che
hai in mano. Per vincere bisogna allora imparare a distinguere quelli,
ed è la parte più istruttiva del gioco. Se invece si è indulgenti, ogni altro
ritaglio pesa un poco e nessuno pesa molto, e si impara meno. Il grado giusto
di severità si trova per tentativi, e cambia da una raccolta di foto
all'altra.

[Nessuno ha dovuto dire che nella foto c'era un gatto: la risposta giusta la
conosciamo già, perché i due ritagli li abbiamo fatti noi]{.pt-matita}.
Eppure, per vincere, bisogna capire parecchie cose: che muso e coda
appartengono allo stesso animale, e che quel pelo e quel muro fanno parte
della stessa scena. Serve un'idea di *che cosa* raffigura ogni ritaglio,
perché è l'unico modo per riconoscere il gemello in mezzo a centonovantotto
estranei.

Così, almeno, sembra a prima vista; in realtà ci sono modi di vincere senza
aver capito niente, e il più semplice è confrontare i colori dei due ritagli.
Queste scorciatoie sono il problema centrale dell'apprendimento
auto-supervisionato.

`````

`````{tab} Superiore

Sia $\mathcal{B} = \{\mathbf{x}_1, \dots, \mathbf{x}_N\}$ un batch di $N$
immagini. Per ciascuna immagine si campionano due trasformazioni indipendenti
$T_1, T_2 \sim \mathcal{T}$, dove $\mathcal{T}$ è la famiglia delle
trasformazioni ammesse, e si ottengono le viste
$\tilde{\mathbf{x}}_k^{(1)} = T_1(\mathbf{x}_k)$ e
$\tilde{\mathbf{x}}_k^{(2)} = T_2(\mathbf{x}_k)$, per un totale di $2N$ viste.

Un encoder $f_\theta$ (una ResNet, o un ViT) trasforma ogni vista nella
rappresentazione $\mathbf{h} = f_\theta(\tilde{\mathbf{x}})$; una **testa di
proiezione** (*projection head*) $g_\phi$, cioè un piccolo MLP, la porta poi
in uno spazio di dimensione minore, $\mathbf{z} = g_\phi(\mathbf{h})$, nel
quale si calcola la perdita. Nei compiti a valle, tuttavia, si riusa
$\mathbf{h}$ e non $\mathbf{z}$, perché la proiezione impara a scartare
l'informazione che la perdita chiede di ignorare (il colore, la posizione del
ritaglio), mentre a un compito diverso quell'informazione può servire.

La perdita usata è la **NT-Xent** (*normalized temperature-scaled cross
entropy*), cioè una InfoNCE {cite}`oord2018representation` calcolata sulle
viste. Per la coppia positiva $(i, j)$ si ha:

$$
\ell_{i,j} = -\log
\frac{\exp\big(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau\big)}
{\displaystyle\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]}\,
\exp\big(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau\big)},
\qquad
\mathrm{sim}(\mathbf{u},\mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}
{\lVert \mathbf{u} \rVert \, \lVert \mathbf{v} \rVert},
$$

dove $\mathbf{z}_i$ e $\mathbf{z}_j$ sono le proiezioni delle due viste della
stessa immagine, $\mathrm{sim}$ è la similarità coseno e $\tau > 0$ è la
temperatura. La temperatura stabilisce quanto il denominatore sia dominato dai
suoi termini più grandi. In particolare, al diminuire di $\tau$ contano quasi
soltanto i negativi più simili all'ancora $\mathbf{z}_i$ (*anchor*), cioè
alla vista di partenza: sono i negativi che contendono il posto al
positivo. Il valore adatto di $\tau$ si trova per tentativi, e cambia
da un dataset all'altro.

La somma al denominatore corre sulle altre $2N-1$ viste del batch, cioè sul
positivo $\mathbf{z}_j$ e sulle $2N-2$ viste che fanno da negativi. Si noti
che queste viste sono negativi per costruzione, non per contenuto: due foto
diverse dello stesso gatto, o di due gatti, finite nello stesso batch si
respingono comunque. Sono i **falsi negativi** (*false negatives*), e sono
tanto più frequenti quanto più il batch è grande rispetto al numero di classi
presenti nei dati.

La perdita totale è la media di $\ell_{i,j}$ su tutte le $2N$ coppie ordinate.
Si tratta della stessa InfoNCE che allinea immagini e didascalie nella sezione
{doc}`Allineare due spazi </VisioneLinguaggio/allineare-due-spazi>`, con una
differenza sostanziale: là il positivo è la didascalia scritta da una persona,
qui è una seconda copia deformata della stessa immagine. In altri termini, [la
supervisione non viene dal linguaggio, ma dalla trasformazione]{.pt-matita}.

Il ruolo di $\tau$ si vede chiaramente nel gradiente. Posto
$s_{ik} = \mathrm{sim}(\mathbf{z}_i, \mathbf{z}_k)$ e detto $p_{ik}$ il peso
che la softmax del denominatore assegna al termine $k$, si ha

$$
\frac{\partial \ell_{i,j}}{\partial s_{ik}} = \frac{1}{\tau}\big(p_{ik} -
\mathbb{1}_{[k = j]}\big):
$$

ogni negativo è respinto con una forza proporzionale a $p_{ik}$. Al diminuire
di $\tau$ questi pesi si concentrano sui negativi più simili all'ancora, detti
**negativi difficili** (*hard negatives*), mentre il fattore $1/\tau$
amplifica l'intero gradiente.

La InfoNCE ammette inoltre una lettura nella teoria dell'informazione. Se
il positivo va riconosciuto fra $M$ candidati, e i negativi sono indipendenti,
vale $I(\mathbf{z}; \mathbf{z}') \geq \log M - \mathcal{L}$
{cite}`oord2018representation`, dove $I$ è l'informazione mutua,
$\mathcal{L}$ il valore atteso di $\ell_{i,j}$ e, nel nostro caso,
$M = 2N - 1$. In SimCLR i negativi vengono a coppie dalla stessa immagine, e
il limite va quindi letto come ordine di grandezza. Osserviamo che il limite
non supera mai $\log M$: con pochi candidati la perdita non può garantire
molta informazione, ed è un'altra ragione per cui il numero dei negativi
conta.

`````

In PyTorch tutto questo richiede una decina di righe. Le descrizioni dei
ritagli si dispongono in una matrice, una per riga: prima un ritaglio di ogni
foto (il ritaglio A), poi l'altro (il ritaglio B), con le foto nello stesso
ordine. Ad esempio, con tre foto le righe 1, 2 e 3 sono
i ritagli A e le righe 4, 5 e 6 i ritagli B, quindi la gemella della riga 2 è
la riga 5, tre righe più in basso. In generale, con $N$ foto, la gemella della
riga $i$ è la riga $i+N$ (e quella della riga $i+N$ è la riga $i$), e il
programma calcola da sé questa corrispondenza.

```python
import torch
import torch.nn.functional as F

def nt_xent(z, tau=0.5):
    """z: (2N, d). Le prime N righe sono le viste A, le seconde le viste B
    nello stesso ordine: la gemella della riga i e' la riga i+N."""
    n = z.shape[0] // 2
    z = F.normalize(z, dim=1)          # sulla sfera: il prodotto e' un coseno
    sim = (z @ z.t()) / tau            # (2N, 2N) coseni su temperatura
    sim.fill_diagonal_(float("-inf"))  # nessuna vista e' positiva di se stessa
    riga = torch.arange(2 * n, device=z.device)
    bersagli = (riga + n) % (2 * n)    # la gemella della riga i: i+N, oppure i-N
    return F.cross_entropy(sim, bersagli)   # cross-entropy per riga, mediata
```

Nel codice non compaiono etichette né elenchi di categorie. La risposta
giusta è un numero di riga, e a fornirla è soltanto l'ordine in cui abbiamo
disposto le due viste. La temperatura predefinita, `tau=0.5`, è il valore che
gli autori di SimCLR trovano migliore su CIFAR-10, mentre su ImageNet il
valore che rende di più è $0{,}1$ {cite}`chen2020simple`.

## Scegliere le trasformazioni è scrivere il compito

Nella data augmentation una trasformazione era ammessa se non cambiava
l'etichetta. Qui un'etichetta non c'è, e sono le trasformazioni stesse a
definire il compito. Chiedere che due viste finiscano
vicine significa infatti dire al modello *a che cosa deve essere
indifferente*. Ad esempio, se ruotiamo le immagini gli insegniamo che
l'orientamento non conta; se ne cambiamo il colore, gli insegniamo che il
colore non conta. [L'elenco delle trasformazioni ammesse stabilisce che cosa
il modello considererà «la stessa cosa»]{.pt-matita}.

Negli esperimenti di SimCLR la combinazione decisiva è quella del ritaglio
casuale con il disturbo del colore, e dal motivo per cui il disturbo del colore
è indispensabile viene la lezione più generale di quegli esperimenti.

`````{tab} Elementare

Torniamo ai ritagli sul tavolo. C'è un modo di barare, e un modello pigro lo
trova subito: due ritagli della stessa fotografia hanno quasi sempre gli
stessi colori. La foto del gatto sul divano rosso è rossastra dappertutto, e
quella della spiaggia è dappertutto azzurra e color sabbia. Per trovare il
gemello basta allora guardare la tinta media, senza capire *niente* dei
soggetti raffigurati.

Una scorciatoia di questo tipo rovina un pretesto, perché il modello vince il
gioco senza imparare nulla di utile. Il rimedio è togliergli l'indizio: si
cambia il colore dei due ritagli in modo indipendente, così che uno diventi
più caldo e l'altro più freddo. A quel punto la tinta non basta più a
decidere, e per ritrovare il gemello resta soprattutto l'indizio che volevamo
fin dall'inizio, cioè la forma delle cose.

`````

`````{tab} Superiore

Se una statistica di basso livello basta a risolvere il pretesto,
l'ottimizzazione la sfrutta, perché è la via più facile per arrivare a una
perdita bassa. Il fenomeno si chiama **shortcut learning** (apprendimento per
scorciatoie).

Nel caso di SimCLR la statistica è la distribuzione dei colori: due ritagli
della stessa immagine hanno istogrammi cromatici molto simili, che bastano
quasi da soli a identificare la coppia. Gli autori presentano questo fatto
come una congettura, e lo illustrano con gli istogrammi dei ritagli di due
immagini. Con un'ablazione dimostrano invece che è indispensabile comporre il
ritaglio con il **disturbo del colore** (*color distortion*: jitter di
luminosità, contrasto, saturazione e tinta, più una conversione in scala di
grigi applicata con probabilità bassa). Nessuna delle due trasformazioni,
presa singolarmente, produce rappresentazioni utili, mentre la loro
composizione sì {cite}`chen2020simple`.

In generale, in un compito auto-supervisionato le invarianze imposte e le
scorciatoie disponibili sono due aspetti della stessa cosa. Ogni
trasformazione applicata toglie un indizio, e l'indizio che *non* togliamo
diventa la strada che il modello seguirà.

`````

Il meccanismo si può osservare in una ventina di righe di codice, senza
addestrare nulla. Costruiamo duecento immagini artificiali, ciascuna con una
propria dominante di colore, da ognuna estraiamo due ritagli casuali e
proviamo ad accoppiarli usando soltanto l’istogramma dei colori. L'istogramma
conta quanti pixel di ogni tinta ci sono in un ritaglio, senza tener conto di
dove si trovano: descrive i colori di un'immagine e ignora completamente la
forma.

```python
import numpy as np

rng = np.random.default_rng(0)
N, LATO, RITAGLIO, BIN = 200, 64, 24, 8

# Ogni "immagine" ha una dominante di colore propria (la sua firma cromatica)
# piu' una texture casuale: due ritagli qualunque ne ereditano la dominante.
dominante = rng.uniform(0.2, 0.8, size=(N, 1, 1, 3))
rumore = 0.15 * rng.standard_normal((N, LATO, LATO, 3))
immagini = np.clip(dominante + rumore, 0, 1)

def ritaglia(img):
    i, j = rng.integers(0, LATO - RITAGLIO, size=2)
    return img[i:i + RITAGLIO, j:j + RITAGLIO]

def istogramma(r):
    # 8 bin per canale, concatenati e normalizzati: 24 numeri per ritaglio
    h = [np.histogram(r[..., c], bins=BIN, range=(0, 1))[0] for c in range(3)]
    h = np.concatenate(h).astype(float)
    return h / h.sum()

def accoppia(vista_a, vista_b):
    # per ogni ritaglio di A, il ritaglio di B con l'istogramma piu' vicino
    d = ((vista_a[:, None, :] - vista_b[None, :, :]) ** 2).sum(-1)
    return (d.argmin(axis=1) == np.arange(len(vista_a))).mean()

def colore_casuale(r):
    # jitter di colore: guadagno per canale + luminosita', estratti per ritaglio
    g = rng.uniform(0.6, 1.4, size=3)
    return np.clip(r * g + rng.uniform(-0.2, 0.2), 0, 1)

A = [ritaglia(x) for x in immagini]
B = [ritaglia(x) for x in immagini]

nudi_a = np.array([istogramma(r) for r in A])
nudi_b = np.array([istogramma(r) for r in B])
jit_a = np.array([istogramma(colore_casuale(r)) for r in A])
jit_b = np.array([istogramma(colore_casuale(r)) for r in B])

print("solo ritaglio:          ", round(accoppia(nudi_a, nudi_b), 3))
print("ritaglio + colore:      ", round(accoppia(jit_a, jit_b), 3))
print("livello del caso:       ", round(1 / N, 3))
```

```text
solo ritaglio:           0.955
ritaglio + colore:       0.05
livello del caso:        0.005
```

Con il solo ritaglio, l'istogramma dei colori abbina correttamente il 95,5%
dei ritagli. In queste immagini artificiali, però, il colore è per
costruzione l'unico indizio, quindi il numero mostra il meccanismo e non dice
quanto la scorciatoia pesi nelle fotografie vere, dove due ritagli della
stessa scena hanno in comune soltanto una parte dei colori.

Aggiungendo il disturbo del colore, la stessa scorciatoia abbina correttamente
il 5% dei ritagli. Il termine di paragone è il risultato che si otterrebbe
tirando a indovinare: con duecento candidati fra cui scegliere si indovina una
volta su duecento, cioè nello 0,5% dei casi. Il 5% è ancora parecchie volte
questo valore, anche se, su duecento prove, una percentuale del genere ha un
suo margine d'incertezza. Il disturbo, quindi, non elimina l'indizio ma lo
rende inaffidabile, e questo basta perché al modello convenga cercarne uno
migliore. In definitiva, la difficoltà del pretesto dipende dalle
trasformazioni che abbiamo scelto, e non dai dati.

## Il prezzo dei negativi

In SimCLR i negativi sono le altre viste dello stesso batch, cioè quelle
elaborate nello stesso passo di addestramento. La scelta è comoda, ma lega il
numero dei negativi alla dimensione del batch. [Con pochi negativi, infatti,
il compito è facile e si impara poco]{.pt-matita}: riconoscere il positivo fra
tre candidati è quasi ovvio, fra quattromila no. Servono quindi batch grandi,
oppure un addestramento molto più lungo. Gli autori misurano che con cento
epoche di addestramento i batch grandi danno risultati nettamente migliori, e
che allungando l'addestramento il distacco si riduce fino a sparire.

Un batch grande, però, deve restare per intero nella memoria degli
acceleratori mentre si calcolano i gradienti. SimCLR arriva a $8192$ immagini
per batch, e per gestirne $4096$ usa $128$ acceleratori in parallelo: una
configurazione fuori dalla portata di chi non dispone di un centro di calcolo.

La soluzione era comparsa qualche mese prima di SimCLR, e si chiama MoCo, da
*Momentum Contrast*: non nasce quindi come risposta a SimCLR, ma come
tentativo di risolvere lo stesso problema, già noto. MoCo parte da una
domanda: perché i negativi dovrebbero essere per forza le altre viste dello
stesso batch? L'idea è separare due grandezze che in SimCLR coincidono, cioè
il numero di negativi che il modello vede e il numero di immagini che si
elaborano insieme.

`````{tab} Elementare

Adesso non cerchi più il gemello fra i duecento ritagli che hai sul tavolo, ma
fra tutti quelli che hai visto nell'ultima ora, conservati in una scatola a
scorrimento. Ogni volta che arrivano ritagli nuovi li metti sopra e butti via
i più vecchi: in questo modo la scatola contiene sempre lo stesso numero di
ritagli, qualunque sia la grandezza del mazzo che guardi in una volta sola.

C'è però un problema: chi giudica la somiglianza sei tu, e tu continui a
imparare. Le descrizioni scritte mezz'ora fa, quindi, seguono
criteri diversi da quelli di adesso, e confrontarle con quelle nuove è come
paragonare misure prese con due righelli diversi.

La soluzione è affidare le descrizioni a una copia di te stesso che cambia
idea molto lentamente: a ogni passo la copia conserva novecentonovantanove
millesimi dei criteri che aveva e prende un millesimo dei criteri che hai tu
adesso. In questo modo è abbastanza aggiornata da dare descrizioni sensate, e
abbastanza lenta perché tutti i ritagli nella scatola restino confrontabili
fra loro.

`````

`````{tab} Superiore

MoCo {cite}`he2020momentum` riformula l'apprendimento contrastivo come la
costruzione di un **dizionario dinamico**. Il preprint di MoCo è del novembre
2019, quello di SimCLR del febbraio 2020: all'epoca, quindi, il termine di
paragone di MoCo erano i *memory bank* della generazione precedente.

La vista-ancora entra in un encoder $f_{\theta_q}$, che produce la *query*
$\mathbf{q}$, mentre le altre viste entrano in un secondo encoder
$f_{\theta_k}$, che produce le *chiavi*. Le chiavi si accumulano in una coda
FIFO $\mathcal{C}$ di dimensione fissa (nel lavoro originale $65\,536$
elementi): a ogni passo si aggiungono in coda le chiavi del mini-batch
corrente e si scartano le più vecchie. La perdita è una InfoNCE calcolata sul
positivo $\mathbf{k}_+$ (la chiave dell'altra vista della stessa immagine,
calcolata sul batch corrente e quindi fuori dalla coda) e sui negativi
presenti nella coda:

$$
\mathcal{L}_{\mathbf{q}} = -\log
\frac{\exp(\mathbf{q}^\top \mathbf{k}_+/\tau)}
{\exp(\mathbf{q}^\top \mathbf{k}_+/\tau)
+ \sum_{\mathbf{k} \in \mathcal{C}} \exp(\mathbf{q}^\top \mathbf{k}/\tau)},
$$

dove $\tau$ è la temperatura, che nel lavoro originale vale $0{,}07$, un
valore più basso di quelli usati in SimCLR. Grazie alla coda, il numero di
negativi non dipende più dalla dimensione del batch.

C'è poi un dettaglio che tornerà a proposito di BYOL, nel paragrafo «Fare a
meno dei negativi». Con la batch normalization, le statistiche del batch
lasciano passare informazione fra la query e la sua chiave, e il modello la
sfrutta come scorciatoia. MoCo lo impedisce rimescolando l'ordine dei
campioni prima di distribuirli sulle GPU per l'encoder delle chiavi
(*shuffling BN*), in modo che la query e la chiave positiva usino statistiche
calcolate su gruppi di campioni diversi.

Resta il problema della coerenza delle chiavi. Se $\theta_k$ cambiasse a ogni
passo come $\theta_q$, chiavi accodate in momenti diversi sarebbero prodotte
da encoder diversi, e i loro prodotti scalari non sarebbero confrontabili. La
soluzione consiste nel mantenere l'encoder delle chiavi come media mobile
esponenziale di quello delle query, senza addestrarlo per retropropagazione:

$$
\theta_k \;\leftarrow\; m\, \theta_k + (1 - m)\, \theta_q,
$$

dove $m \in [0, 1)$ è il coefficiente di momento, molto vicino a uno (nel
lavoro originale $m = 0{,}999$), e $\theta_q$ sono i parametri aggiornati dal
gradiente. Con $m$ piccolo il metodo peggiora nettamente, e senza momento non
converge affatto. È la lentezza dell'aggiornamento a rendere confrontabili
fra loro chiavi entrate in coda a centinaia di passi di distanza: una coda da
$65\,536$ chiavi, con mini-batch da $256$, copre esattamente $256$ passi di
addestramento.

`````

La copia dell'encoder che si aggiorna di un millesimo alla volta e fa da
riferimento senza ricevere gradiente è una media mobile esponenziale dei pesi.
Sulla stessa costruzione si basano le {doc}`architetture JEPA
</WorldModels/jepa>`, nelle quali l'encoder che fornisce il bersaglio segue
per media mobile l'encoder del contesto. In MoCo la media mobile mantiene
coerente la coda dei negativi; in BYOL servirà a farne del tutto a meno.

## Fare a meno dei negativi

La necessità dei negativi sembrava indiscutibile. Se non ci sono immagini da
cui distinguersi, che cosa impedisce al modello di descrivere *tutte* le
immagini nello stesso identico modo? Per la funzione di perdita questa
sarebbe la risposta perfetta: due viste descritte in modo identico non
lasciano niente da correggere, quindi il modello non ha alcun motivo di
cercare oltre. Questa risposta vuota, che risolve il compito senza guardare le
immagini, si chiama **collasso** (*collapse*), e i negativi esistono apposta
per renderla impossibile.

Nel 2020 BYOL {cite}`grill2020bootstrap` adotta una soluzione che, secondo
quel ragionamento, non dovrebbe funzionare: elimina i negativi, usa due reti e
chiede a una di predire l'uscita dell'altra. Nonostante questo, il modello non
collassa.

`````{tab} Elementare

Un allievo e un insegnante guardano la stessa foto, ciascuno attraverso un
ritaglio diverso. L'insegnante compila la sua scheda; l'allievo, che ha
davanti soltanto il proprio ritaglio, deve indovinare che cosa ha scritto
l'insegnante, e il punteggio misura quanto le due schede coincidono. Non c'è
nient'altro in gioco: nessuna foto rivale da respingere, nessuna penalità,
soltanto la richiesta «avvicinati a lui».

Se i due fossero alla pari, la scappatoia sarebbe evidente: mettersi d'accordo
su una riga sola, «un'immagine», da scrivere qualunque cosa capiti sotto gli
occhi. Le schede sarebbero identiche e il punteggio pieno, senza che nessuno
dei due abbia guardato la foto. Questo è il collasso, e [a impedirlo qui non
c'è nessuna forza che allontani: ci sono due asimmetrie]{.pt-matita}.

L'insegnante non è una seconda persona chiamata da fuori, ma una copia lenta
dell'allievo: i suoi criteri si mescolano poco alla volta con quelli
dell'allievo di oggi. Verrebbe da chiedersi che cosa si possa imparare da una
copia di sé stessi. La risposta è che l'insegnante non sa di più dell'allievo,
ma sa un'altra cosa, perché sta guardando l'altro ritaglio. Ciò che l'allievo
impara, quindi, non viene dall'insegnante, ma dal confronto fra due sguardi
diversi sulla stessa scena; l'insegnante serve a tenere fermo il metro di
giudizio mentre l'allievo cambia.

La prima asimmetria è che l'insegnante non riceve punteggio: nessuno corregge
le sue risposte in base al risultato, e per questo non può accordarsi con
l'allievo su una risposta comoda per entrambi. Si limita a seguirlo, in
ritardo.

La seconda asimmetria riguarda il percorso della risposta: soltanto l'allievo
ha una **testa di predizione**, una specie di traduttore personale con cui
rielabora la propria scheda prima del confronto. All'allievo non si chiede di
scrivere la stessa scheda dell'insegnante, ma una scheda che, passata
attraverso il suo traduttore, diventi quella dell'insegnante. La richiesta è
più debole, perché i due possono scrivere in due lingue diverse, purché si
possa tradurre dall'una all'altra.

Non era scontato che due asimmetrie bastassero a tenere lontana la risposta
vuota, ma il risultato è solido e riproducibile. La spiegazione è arrivata
dopo, un pezzo alla volta, da calcoli fatti su modelli semplificati, e non è
ancora completa: in quei calcoli contano le due asimmetrie, ma contano anche
la lentezza della copia e qualche altro freno dell'addestramento.

`````

`````{tab} Superiore

BYOL usa due reti. La rete **online**, di parametri $\theta$, è composta da
encoder, proiettore e testa di predizione $q_\theta$; la rete **target**, di
parametri $\xi$, ha soltanto encoder e proiettore. Date due viste
$\mathbf{v}$ e $\mathbf{v}'$ della stessa immagine, si minimizza l'errore
quadratico fra la predizione della rete online e la proiezione della rete
target, entrambe normalizzate:

$$
\mathcal{L}_{\theta,\xi} =
\left\lVert
\frac{q_\theta(\mathbf{z}_\theta)}{\lVert q_\theta(\mathbf{z}_\theta) \rVert_2}
- \frac{\mathbf{z}'_\xi}{\lVert \mathbf{z}'_\xi \rVert_2}
\right\rVert_2^2
= 2 - 2 \cdot
\frac{\langle q_\theta(\mathbf{z}_\theta),\, \mathbf{z}'_\xi \rangle}
{\lVert q_\theta(\mathbf{z}_\theta) \rVert_2 \cdot \lVert \mathbf{z}'_\xi \rVert_2},
$$

dove $\mathbf{z}_\theta$ è la proiezione della vista $\mathbf{v}$ nella rete
online, $\mathbf{z}'_\xi$ è la proiezione della vista $\mathbf{v}'$ nella rete
target e $q_\theta$ è la testa di predizione; la perdita si rende simmetrica
scambiando le due viste. Il gradiente aggiorna soltanto $\theta$, mentre i
parametri della rete target seguono la stessa media mobile di MoCo,
$\xi \leftarrow m\, \xi + (1-m)\, \theta$, con $m$ inizializzato a $0{,}996$
e portato verso uno durante l'addestramento.

[La soluzione costante è un minimo della perdita, ma nelle configurazioni di
BYOL non viene raggiunta]{.pt-matita}. Le indicazioni sui fattori che tengono
la dinamica lontana da questa soluzione vengono, per ora, da analisi condotte
su modelli lineari semplificati {cite}`tian2021understanding`. In queste
analisi intervengono tutti insieme la testa di predizione, lo stop-gradient,
la media mobile e il decadimento dei pesi, e fra questi fattori spiccano due
asimmetrie.

La prima è lo **stop-gradient**: il ramo target non riceve gradiente, quindi
non può «accordarsi» con l'altro ramo e si limita a seguirlo in ritardo. La
seconda riguarda la testa $q_\theta$, presente da un lato solo: di
conseguenza l'obiettivo effettivo dell'encoder online è produrre un'uscita da
cui $q_\theta$ *possa predire* $\mathbf{z}'_\xi$, e non $\mathbf{z}'_\xi$
stesso, e questo è un vincolo più debole.

Un lavoro successivo, SimSiam {cite}`chen2021exploring`, ha tolto la media
mobile dall'elenco degli elementi necessari a evitare il collasso (con la
testa di predizione ben regolata, e qualche punto di accuratezza in meno),
conservando le due asimmetrie. Senza stop-gradient, o senza la testa di
predizione, la soluzione collassa.

Una prima spiegazione, molto discussa, attribuiva l'assenza di collasso alla
batch normalization: le statistiche calcolate sul batch avrebbero introdotto
un contrasto implicito fra le immagini. Gli autori stessi di BYOL l'hanno
smentita, riaddestrando il modello con una normalizzazione che non usa le
statistiche del batch {cite}`richemond2020byol`. Per quanto se ne è capito, il
meccanismo è dinamico: non dipende da una forza repulsiva, ma dalla
traiettoria dell'ottimizzazione, che di fatto non passa per il punto
degenere. Una dimostrazione per il caso generale non esiste ancora.

`````

## DINO: insegnare a sé stessi

Un terzo modo di formulare la stessa idea cambia il bersaglio che una rete
riceve dall'altra: al posto di un vettore da rendere simile a un altro c'è una
distribuzione di probabilità su molte componenti, da riprodurre così com'è.
Lo schema è quello della distillazione, in cui un modello impara imitando le
risposte di un altro modello invece delle etichette vere. La particolarità è
che qui l'insegnante non è un modello più grande già addestrato, ma una media
mobile dello studente stesso. Da questo deriva il nome DINO
{cite}`caron2021emerging`, contrazione di *self-distillation with no labels*.

`````{tab} Elementare

L'allievo e l'insegnante siedono allo stesso banco e guardano la stessa foto,
attraverso due ritagli diversi. Questa volta cambia il foglio: al posto della
scheda scritta a mano c'è un modulo prestampato con sessantacinquemila
caselle, e l'insegnante distribuisce sulle caselle la sua fiducia («70% la
casella 4012, 20% la 891, il resto sparso»). Nessuno ha stabilito che cosa
significhi la casella 4012: lo decide l'insegnante, che la usa sempre per le
stesse cose.
L'allievo riceve un modulo identico e un altro ritaglio, con il compito di
riempire il modulo nello stesso modo.

I due ritagli non sono equivalenti: all'insegnante ne tocca sempre uno grande,
che copre più di metà della foto, mentre all'allievo capitano anche ritagli
minuscoli. Da un pezzetto di pelo, quindi, l'allievo deve indovinare le
percentuali scritte da chi aveva davanti mezzo cane.

Un modulo di questo tipo si può riempire anche senza guardare la foto, in due
modi opposti, e contro ciascuno serve una contromisura. Per seguire il calcolo
a mente conviene usare tre caselle invece di sessantacinquemila.

Il primo trucco è segnare sempre la stessa casella: se l'insegnante scrive
«100% la prima» su qualunque foto, l'allievo indovina a occhi chiusi, e
nessuno dei due ha guardato niente.

La prima contromisura è un registro. Le risposte dell'insegnante nascono come
punteggi grezzi, uno per casella, che poi si trasformano in percentuali. Il
registro conserva la media dei punteggi che l'insegnante ha dato finora, e la
sottrae ai punteggi prima di quella trasformazione. Se l'insegnante
dava sempre $(5;\ 2;\ 2)$, che in percentuali fanno circa
$(0{,}9;\ 0{,}05;\ 0{,}05)$, il registro contiene $(5;\ 2;\ 2)$. Dopo la
sottrazione restano tre zeri, cioè punteggi tutti uguali, e punteggi uguali
danno percentuali uguali: il modulo che arriva all'allievo diventa
$(0{,}33;\ 0{,}33;\ 0{,}33)$. Un foglio così non dice niente, e la
scorciatoia non serve più.

Il secondo trucco nasce dalla prima contromisura stessa: distribuire la
fiducia in parti uguali, «33% ciascuna», così che nessuna casella dica più
delle altre. Contro questo trucco interviene sul foglio una seconda mano, che
prima della consegna accentua le differenze. Dove l'insegnante aveva scritto
$(0{,}40;\ 0{,}35;\ 0{,}25)$, all'allievo arriva qualcosa di più vicino a
$(0{,}49;\ 0{,}35;\ 0{,}15)$: la prima casella è salita, l'ultima è scesa, e
il distacco fra le due è più che raddoppiato. [Le due mani tirano in
direzioni opposte e si bilanciano a vicenda]{.pt-matita}.

A questo punto accade qualcosa che nessuno aveva chiesto. Al suo interno
l'allievo divide la foto in tessere e, a ogni passaggio, decide quanta
attenzione dare a ciascuna (le reti che funzionano così si chiamano
Transformer). Questa attenzione è un numero per tessera, e un numero si può
tradurre in un colore. Colorando in questo modo la foto vista da un allievo
allenato con questo gioco, si vedono comparire i contorni degli oggetti, come
la sagoma del cane staccata dallo sfondo. Eppure, nel materiale di
addestramento, nessuno aveva ritagliato a mano gli oggetti.

Nessuno sa dire con certezza perché succeda. Un'ipotesi plausibile riguarda
il compito dell'allievo: deve ricostruire da un pezzetto la risposta
dell'insegnante, che ha visto mezza foto, e per riuscirci gli conviene
riconoscere gli oggetti, che restano gli stessi da un ritaglio all'altro anche
quando cambiano dimensione e colore. Resta però un'ipotesi.

`````

`````{tab} Superiore

Lo studente $g_{\theta_s}$ e l'insegnante $g_{\theta_t}$ hanno la stessa
architettura (un ViT {cite}`dosovitskiy2021image`, oppure una CNN) e producono
ciascuno un vettore di dimensione $K$ (nel lavoro originale $K = 65\,536$),
che una softmax con temperatura trasforma in una distribuzione di
probabilità. La perdita è la cross-entropia fra le due distribuzioni:

$$
\min_{\theta_s} \; H\big(P_t(\mathbf{x}), P_s(\mathbf{x}')\big),
\qquad
H(a, b) = -\sum_{i=1}^{K} a^{(i)} \log b^{(i)},
$$

dove $P_t$ e $P_s$ sono le distribuzioni prodotte dall'insegnante e dallo
studente su due viste diverse $\mathbf{x}$ e $\mathbf{x}'$ della stessa
immagine. I parametri $\theta_t$ seguono una media mobile di $\theta_s$, come
in MoCo e in BYOL, con stop-gradient sul ramo dell'insegnante. Le viste si
ottengono con la strategia **multi-crop**: due ritagli globali (oltre metà
dell'area) vanno a entrambe le reti, e alcuni ritagli locali piccoli soltanto
allo studente, che deve dunque predire il tutto a partire da una parte.

A evitare il collasso provvedono due operazioni sull'uscita dell'insegnante,
che agiscono in versi opposti. Il **centering** sottrae un vettore
$\mathbf{c}$ ai punteggi grezzi prima che la softmax li trasformi in una
distribuzione; il vettore è aggiornato come media mobile della media del
batch,

$$
\mathbf{c} \;\leftarrow\; m_c\, \mathbf{c} + (1 - m_c)\,
\frac{1}{N}\sum_{i=1}^{N} g_{\theta_t}(\mathbf{x}_i),
$$

dove $N$ è la dimensione del batch e $m_c$ il coefficiente di media mobile
del centro. In questo modo il centro segue la risposta media dell'insegnante e
impedisce che una coordinata domini per tutte le immagini. Usato da solo,
però, il centering spinge verso la distribuzione uniforme.

Lo **sharpening** ha l'effetto opposto: la temperatura dell'insegnante è
tenuta più bassa di quella dello studente ($0{,}04$–$0{,}07$ contro $0{,}1$),
e questo rende $P_t$ più concentrata e scoraggia la distribuzione uniforme.
[L'equilibrio fra le due operazioni tiene il sistema lontano da entrambe le
forme di collasso]{.pt-matita}.

Il fenomeno più notevole, però, non riguarda la perdita, ma ciò che si
osserva dopo l'addestramento. Nell'ultimo strato di un ViT addestrato in
questo modo, le mappe di auto-attenzione del token di classe si concentrano
sui contorni degli oggetti, al punto che, applicando a esse una soglia, si
ottengono maschere di segmentazione grossolane ma sensate
{cite}`caron2021emerging`. In un ViT addestrato con le etichette questa
struttura non emerge altrettanto nettamente.

Gli autori la presentano come una proprietà emergente, osservata ma non
spiegata. Un'ipotesi plausibile è che il multi-crop, chiedendo di predire il
tutto a partire da una parte, favorisca le rappresentazioni che codificano gli
oggetti; resta però un'ipotesi.

`````

## Nascondere tre quarti dell'immagine

L'altra grande famiglia non chiede al modello di riconoscere qualcosa, ma di
ricostruire. È il compito della parola coperta, con cui si pre-addestrano i
modelli di linguaggio, applicato ai pixel; nell'audio la stessa idea è alla
base di wav2vec 2.0 e HuBERT. Sulle immagini, tuttavia, questo compito ha dato
a lungo risultati peggiori che sul testo. Il MAE (*masked autoencoder*, cioè
una rete che impara a ricostruire le parti coperte) {cite}`he2022masked` ha
mostrato che servono due condizioni insieme: coprire una frazione molto alta
dell'immagine, e far lavorare la parte più grande della rete soltanto sulle
parti rimaste scoperte.

`````{tab} Elementare

Se in una pagina copri una parola su sette, per indovinare le parole coperte
devi conoscere bene la lingua. Se invece in una fotografia copri un pixel su
sette, per indovinarli non devi sapere niente: basta guardare i pixel intorno
e farne la media, perché un pixel somiglia moltissimo ai suoi vicini. Le
immagini, infatti, sono ridondanti nello spazio in un modo in cui il testo non
lo è: ogni parola porta un'informazione propria, mentre ogni pixel ripete in
gran parte quella del pixel accanto.

Per questo il gioco funziona soltanto se si copre moltissimo. La fotografia si
divide prima in tessere quadrate, come un mosaico, e poi se ne coprono tre su
quattro. I buchi diventano così grandi che nessuna media dei vicini riesce a
riempirli, e per indovinare che cosa c'è sotto un rettangolo enorme bisogna
aver capito la scena («è un cane, quindi lì continua la zampa»). Il compito
smette di essere un esercizio di ritocco e diventa un esercizio di
comprensione.

Il lavoro è diviso fra due parti della rete, ed è da questa divisione che
viene il vantaggio. La prima parte, quella grande, guarda soltanto le tessere
rimaste scoperte, cioè un quarto del totale, e si fa un'idea della scena; la
seconda, molto più piccola, prende quell'idea e disegna il contenuto delle
tessere coperte.

La parte grande, che è quella che richiede più calcolo, lavora quindi su un
quarto del materiale, e finito il gioco è l'unica che si conserva: la parte
piccola si butta via, perché serviva soltanto a definire il compito.
[Nascondere tanto rende l'esercizio più difficile *e* più
economico]{.pt-matita}, e quasi mai le due cose vanno insieme.

C'è però uno svantaggio, che nasce dalla richiesta stessa di ridisegnare i
pixel. Sotto le tessere coperte non c'è soltanto la zampa del cane: ci sono
anche il pulviscolo sul vetro e il riflesso della lampada, che nessuno
saprebbe indovinare e che non dicono niente su che cosa raffigura la foto. Il
modello deve dedicare una parte della sua capacità anche a questi dettagli.

`````

`````{tab} Superiore

L'immagine è divisa in patch come in un ViT {cite}`dosovitskiy2021image`, e se
ne maschera una frazione molto alta, campionata uniformemente a caso (nel
lavoro originale il 75%). L'architettura è volutamente asimmetrica. L'encoder,
di grandi dimensioni, riceve in ingresso *soltanto* le patch visibili, senza
alcun segnaposto per quelle mancanti. Il decoder, molto più leggero, riceve la
sequenza completa, cioè le rappresentazioni delle patch visibili più un token
appreso ripetuto in ogni posizione mancante, e ricostruisce con una perdita
quadratica i pixel delle sole patch mascherate. Finito il pre-addestramento il
decoder si scarta, perché serviva a definire il compito.

Le due scelte si sostengono a vicenda: la frazione alta rende il compito
difficile, e rende economico un encoder che vede soltanto le patch visibili.
A causa della ridondanza spaziale del segnale, con una frazione mascherata
bassa il compito si potrebbe risolvere per interpolazione locale, senza alcuna
rappresentazione semantica. Per lo stesso motivo il testo, discreto e denso di
informazione, si accontenta del 15% di BERT {cite}`devlin2019bert`, mentre il
parlato sta nel mezzo (wav2vec 2.0 maschera circa la metà dei tratti).

Poiché l'encoder elabora soltanto il 25% dei token, il costo del passaggio in
avanti scende all'incirca nella stessa proporzione, anzi appena di più. Su
questo punto il costo quadratico dell'attenzione induce spesso a promettere un
guadagno maggiore di quello reale. Siano $N_{\text{tok}}$ il numero di token e
$d$ la dimensione delle rappresentazioni interne (il batch qui non entra,
perché il calcolo è per sequenza). In un blocco Transformer, l'unità che la
{doc}`sezione sull'architettura del Transformer
</Transformers/architettura>` costruirà per intero, quasi tutte le
moltiplicazioni sono lineari in $N_{\text{tok}}$: le proiezioni lineari che da
ogni token ricavano query, chiave e valore, $\mathbf{Q}$, $\mathbf{K}$,
$\mathbf{V}$, la proiezione d'uscita e l'MLP. Soltanto i due prodotti che
legano ogni token a tutti gli altri sono quadratici: quello fra query e
chiavi, che dà la matrice $N_{\text{tok}} \times N_{\text{tok}}$ dei pesi
d'attenzione, e quello fra questi pesi e i valori. È questa parte, e soltanto
questa, a scendere a un sedicesimo quando i token si riducono a un quarto, ma
alle dimensioni in gioco pesa poco.

Se si contano i FLOP di un blocco come $24 N_{\text{tok}} d^2$ (parte lineare)
più $4 N_{\text{tok}}^2 d$ (parte quadratica), per un ViT-B/16 con
$N_{\text{tok}} = 196$ patch e $d = 768$ il termine quadratico vale circa il
4% del totale, e per un ViT-L ($d = 1024$) il 3%. Scendendo a
$N_{\text{tok}} = 49$, il costo del blocco si riduce quindi al 24% di quello
iniziale, cioè a poco meno di un quarto, e non a un sedicesimo.

Gli autori misurano un pre-addestramento da $2{,}8$ a $4{,}1$ volte più rapido
rispetto alla stessa rete in cui l'encoder riceve anche i segnaposto delle
patch coperte: il valore più basso si ottiene con un decoder di otto blocchi
su un ViT-L, il più alto con un decoder di un blocco su un ViT-H. Il calcolo
fatto per l'encoder prevede un'accelerazione di circa $4{,}1$, e il ViT-H con
il decoder di un blocco la raggiunge. Le altre configurazioni restano al di
sotto, perché il valore misurato riguarda il tempo di addestramento nel suo
complesso, e il decoder, che riceve la sequenza completa, dal mascheramento
non trae alcun vantaggio. Più il decoder è leggero, quindi, più ci si
avvicina a quel valore. [Il compito diventa così più difficile e insieme più
economico]{.pt-matita}.

La differenza di fondo rispetto ai metodi contrastivi riguarda il punto in cui
si trova la difficoltà. Nei metodi contrastivi la difficoltà stava nelle
trasformazioni scelte a mano, cioè nelle invarianze imposte dal progettista;
nel MAE sta in un solo iperparametro, la frazione mascherata, e non serve
alcuna augmentation costruita a mano (il MAE usa poco più del ritaglio
casuale). Lo svantaggio è che la perdita è definita nello spazio dei pixel, e
obbliga il modello a impiegare capacità anche su dettagli imprevedibili e
irrilevanti. È l'obiezione che la {doc}`sezione sulla JEPA
</WorldModels/jepa>` muoverà alle architetture generative.

`````

## Come si capisce se ha funzionato

Un modello addestrato in questo modo non classifica niente: di ogni immagine
restituisce soltanto la rappresentazione, cioè la lista di numeri in cui la
riassume. Come si misura, allora, se queste rappresentazioni sono buone? Si
potrebbe rifinire il modello (*fine-tuning*), cioè lasciarlo imparare ancora
un po’ su un compito vero con le etichette, e misurarne l'accuratezza alla
fine. Quel numero, però, non basta, perché mescola due cose diverse: la
qualità della rappresentazione di partenza e la riuscita della rifinitura.

`````{tab} Elementare

Lo strumento standard si chiama **sondaggio lineare**, ed è un esame con le
mani legate. Si prende l'encoder e lo si blocca: da quel momento non impara
più nulla. Poi gli si affianca un giudice volutamente debole, cioè un
classificatore così semplice da non saper riconoscere niente da solo: tutto
quello che sa fare è tracciare una linea dritta fra le descrizioni che
l'encoder produce (i gatti da una parte, i cani dall'altra), aiutandosi con le
etichette di un insieme di foto di prova.

[Se un giudice così sprovveduto supera l'esame, il merito non può essere
suo]{.pt-matita}: vuol dire che nelle descrizioni dell'encoder gatti e cani
erano già separati.

L'esame ha però un limite: promuove soltanto ciò che si può separare con una
linea dritta. Un encoder potrebbe aver capito tutto e averlo scritto in una
forma più contorta, che una linea dritta non riesce a leggere, e l'esame lo
boccerebbe lo stesso. Per questo nessun voto, preso da solo, basta a decidere
la questione.

`````

`````{tab} Superiore

Lo strumento standard è il **sondaggio lineare** (*linear probing*): si
congela completamente l'encoder, si scartano la testa di proiezione e il
decoder, e sulle rappresentazioni si addestra un solo strato lineare con
softmax, usando le etichette di un dataset di valutazione. Nessun gradiente
raggiunge l'encoder e nessuna non linearità viene aggiunta. Se un iperpiano
(una retta, quando le dimensioni sono due) basta a separare le classi, allora
l'informazione era già contenuta nella rappresentazione, e in una forma
direttamente utilizzabile, perché il classificatore lineare non è in grado di
costruirla.

[Il sondaggio, però, misura una grandezza precisa, la **separabilità
lineare**, e non tutta l'informazione presente]{.pt-matita}. Un encoder può
codificare il contenuto di un'immagine in una forma che richiede una funzione
non lineare per essere letta, e la sonda lo penalizzerebbe. Ad esempio, i
metodi generativi come il MAE ottengono in genere risultati peggiori con il
sondaggio lineare che con il fine-tuning completo, mentre per i metodi
contrastivi le due misure sono più vicine.

In altri termini, il sondaggio contiene un'ipotesi su come la rappresentazione
verrà usata, e per questo gli si affianca spesso una sonda ancora più
semplice, la classificazione con i $k$ vicini più prossimi, che non addestra
nulla.

`````

La prova più severa, però, consiste nel cambiare compito. Il {doc}`rilevamento
e la segmentazione </VisioneArtificiale/detection-segmentazione>` non chiedono
che cosa c'è nella foto, ma *dove* si trova. Per rispondere non basta una
rappresentazione che descriva bene l'immagine nel suo insieme: ne serve una che
resti precisa zona per zona, angolo per angolo. Può quindi succedere che un
encoder superi il sondaggio lineare sulla classificazione e poi, usato come
base di un rilevatore, non funzioni, perché ha imparato una rappresentazione
adatta a una sola domanda.

È questo il criterio che conta, perché lo scopo del pre-addestramento è avere
un punto di partenza utile per compiti che, durante l'addestramento, non si
sapeva nemmeno quali sarebbero stati; il pretesto serve soltanto ad arrivarci.

## Dove si mette la difficoltà

I metodi auto-supervisionati per le immagini hanno nomi diversi, ma una
struttura comune. Ci sono i contrastivi, che mettono a confronto (SimCLR,
MoCo); i predittivi, in cui una rete predice l'uscita dell'altra senza
negativi (BYOL, DINO); i generativi, che ricostruiscono le parti coperte (come
il MAE, e si chiamano così perché il loro compito è produrre di nuovo una
parte dell'immagine). Tutti risolvono lo stesso problema: costruire un
compito la cui risposta è già nei dati, e abbastanza difficile da non poter
essere risolto con una scorciatoia. [Li distingue il punto in cui mettono la
difficoltà]{.pt-matita}.

I metodi contrastivi mettono la difficoltà nelle trasformazioni. Il compito in
sé è facile (riconoscere il positivo), e diventa difficile perché le due viste
sono state rese diverse di proposito. Siamo quindi noi a decidere quali
differenze il modello deve imparare a ignorare, e con questa decisione
inseriamo a mano nel compito la nostra conoscenza del problema.

I metodi generativi, invece, mettono la difficoltà nella quantità di
informazione tolta: non c'è nessuna invarianza scelta da noi, ma un solo
iperparametro da regolare, cioè quanta parte dell'immagine si copre. Lo
svantaggio sta nei pixel, perché ricostruirli obbliga a indovinare anche il
granello di polvere e il riflesso, cioè a impiegare capacità su dettagli che
non interessano a nessuno.

I metodi predittivi stanno in mezzo. Anche loro usano le trasformazioni (BYOL
riprende quelle di SimCLR, DINO aggiunge i ritagli piccoli), ma le
trasformazioni da sole non bastano a mantenere difficile il compito, e non c'è
nessuna frazione coperta da regolare. La difficoltà sta nelle differenze fra
le due reti, e sono queste differenze a tenere il sistema lontano dalla
risposta vuota.

Questi tre punti non esauriscono le possibilità: la difficoltà si può mettere
anche dentro la rappresentazione, chiedendo che ciascuno dei numeri che la
compongono dica qualcosa di proprio, invece di ripetere ciò che dicono gli
altri. In questo caso non ci sono negativi da allontanare, e non serve che le
due reti siano diverse, perché la condizione che tiene lontana la risposta
vuota è scritta direttamente nella funzione di perdita.

La sezione sulle {doc}`quattro famiglie </AutoSupervisione/famiglie>`, nel
capitolo sull'auto-supervisione, chiama questo approccio «vincolare le
statistiche», e lo confronta con gli altri in base a una seconda domanda: in
ciascun metodo, che cosa impedisce al modello di rispondere sempre la stessa
cosa?

Da qui partono altre due strade. Nella {doc}`sezione sui world model
</WorldModels/jepa>` la JEPA sposterà la difficoltà in un punto ancora
diverso: si maschera come nel MAE, ma si predice la rappresentazione della
parte nascosta invece dei suoi pixel, e le augmentation costruite a mano
scompaiono del tutto.

Nella {doc}`sezione su visione e linguaggio
</VisioneLinguaggio/allineare-due-spazi>` il positivo da ritrovare sarà la
didascalia della foto, al posto di una sua seconda vista: si mescolano le
immagini e le frasi, e si chiede di rimetterle in coppia. Il compito è lo
stesso, e lo è anche il calcolo; cambia soltanto la provenienza del segnale,
che non viene da una deformazione applicata da noi, ma dal fatto che
qualcuno, pubblicando quell'immagine, ci ha scritto accanto che cosa
raffigurava.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Le etichette devono scriverle delle persone, hanno un costo e non bastano
  mai; le foto senza etichetta, invece, sono praticamente infinite. L'idea è
  inventare un gioco di cui conosciamo già la risposta giusta, senza che
  nessuno debba scriverla, e conservare ciò che il modello ha dovuto capire
  per vincerlo.
- Il gioco più semplice consiste nel ritagliare da ogni foto due pezzi e nel
  chiedere di ritrovare il gemello di ciascuno in mezzo a centinaia di
  ritagli mescolati. Gli altri ritagli, i rivali, si chiamano *negativi*.
- Qui le deformazioni non servono più a evitare che il modello impari a
  memoria: sono esse a definire il compito. Scegliendole diciamo al modello a
  che cosa deve essere indifferente, e ogni indizio che dimentichiamo di
  togliere diventa una scorciatoia. Se i colori non vengono disturbati,
  due ritagli della stessa foto si riconoscono dalla sola tinta
  media, e il modello vince senza aver capito niente.
- Avere tanti rivali è utile, ma occupa molta memoria. I rivali si possono
  conservare in una scatola a scorrimento, riempita da una copia lenta di sé
  stessi, perché le descrizioni vecchie e quelle nuove restino confrontabili.
  Oppure si possono togliere del tutto, mettendo di fronte un allievo e un
  insegnante che è una copia lenta dell'allievo: sorprendentemente, il
  modello non collassa sulla risposta vuota.
- L'altra grande famiglia non chiede di riconoscere ma di ricostruire: si
  coprono tre quarti dell'immagine e si chiede di indovinare che cosa c'era
  sotto. Bisogna coprire così tanto perché un pixel somiglia troppo ai suoi
  vicini: con pochi buchi basta fare una media, e non si impara nulla.
- Per capire se l'addestramento ha funzionato si usa un esame con le mani
  legate: si blocca il modello e gli si affianca un giudice così debole da non
  poter aggiungere niente di suo. Se l'esame va bene, il merito è del modello.
  La prova più severa, però, consiste nel cambiare compito.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Le etichette sono costose e non si possono estendere quanto servirebbe; le
  immagini non etichettate sono abbondanti. L'apprendimento auto-supervisionato
  inventa un pretesto la cui risposta si ricava dai dati, e alla fine ne
  conserva l'encoder, non il compito.
- Nel metodo contrastivo {cite}`chen2020simple` le due viste della stessa
  immagine devono avvicinarsi fra loro e allontanarsi dalle viste delle altre
  immagini (perdita NT-Xent, una InfoNCE con temperatura $\tau$ sulle $2N$
  viste).
- In questo contesto la data augmentation non regolarizza: definisce il
  compito. Scegliere le trasformazioni significa dire al modello a che cosa
  deve essere indifferente, e ogni indizio non rimosso diventa una
  scorciatoia: senza disturbo del colore, due ritagli della stessa foto si
  accoppiano in base al solo istogramma.
- Presi dal batch, i negativi richiedono batch enormi o un addestramento
  molto più lungo. MoCo {cite}`he2020momentum` li conserva in una coda
  riempita da un encoder aggiornato per media mobile, così che restino
  numerosi e coerenti nel tempo. BYOL
  {cite}`grill2020bootstrap` li elimina e non collassa: nelle analisi su
  modelli lineari, a tenerlo lontano dal collasso sono soprattutto le due
  asimmetrie fra le reti (la testa di predizione da un lato e lo stop-gradient
  dall'altro), con il contributo della media mobile e del decadimento dei pesi
  (SimSiam mostra che si può fare a meno della media mobile, perdendo qualche
  punto di accuratezza). Il risultato è solido, ma una spiegazione per il caso
  generale non c'è ancora.
- DINO {cite}`caron2021emerging` addestra lo studente per distillazione da una
  copia lenta di sé stesso, con centering e sharpening che si bilanciano
  contro le due forme di collasso; nelle mappe di attenzione del ViT emergono
  i contorni degli oggetti, senza che sia stata fornita alcuna segmentazione.
- Il MAE {cite}`he2022masked` maschera circa il 75% delle patch (contro il
  15% di BERT: le immagini sono spazialmente ridondanti, e con pochi buchi il
  compito si risolve per interpolazione) e ricostruisce i pixel con un encoder
  che vede soltanto le patch visibili e un decoder leggero, che alla fine si
  scarta.
- La valutazione canonica è il sondaggio lineare sull'encoder congelato: se un
  iperpiano basta a separare le classi, l'informazione era già nella
  rappresentazione. Il sondaggio misura però la separabilità lineare, non
  tutta l'informazione; la prova più severa è il trasferimento al rilevamento
  e alla segmentazione.
```

`````
