---
titolo_ricerca: "Replicare un paper: il metodo, con il Vision Transformer"
descrizione: "Come si replica un articolo scientifico di deep learning: un
  metodo in passi, il caso del Vision Transformer e cosa fare se i numeri non
  tornano."
---
# Replicare un paper

Un articolo scientifico, un *paper* nel gergo della ricerca, si può leggere in
tre modi. Il primo è scorrerlo: in mezz'ora se ne ricava l'idea generale, che
si dimentica nel giro di una settimana. Il secondo è studiarlo, seguendo le
derivazioni fino a capire l'argomento. Il terzo è riprodurlo in codice:
tradurre le equazioni in `nn.Module`, far passare un tensore attraverso il
modello e controllare che l'uscita sia quella attesa. Quest'ultimo è il modo
più severo, perché il codice non accetta i passaggi vaghi. Se il testo dice
"si proietta linearmente", ad esempio, nel codice bisogna scegliere una
matrice, e la matrice ha una forma precisa.

Replicando un paper si impara un metodo che vale anche per tutti gli altri.
Lo metteremo alla prova su un modello che usa due strati descritti più avanti:
la convoluzione, nella {doc}`sezione sulle reti convoluzionali
</DeepLearning/reti-convoluzionali>`, e l’attenzione multi-testa, nella
{doc}`sezione sull’attenzione </Transformers/attenzione>`.

Per ora basta trattare i due strati come scatole chiuse, delle quali si conosce
soltanto la forma del tensore che entra e di quello che esce. Il metodo,
infatti, controlla proprietà che devono valere in ogni caso, indipendentemente
dall'addestramento e quindi già prima di cominciarlo, e che prendono il nome di
**invarianti** (*invariants*). Gli invarianti si verificano dall'esterno, senza
aprire le scatole, e per questo il metodo funziona anche su un paper che non si
è capito fino in fondo. Ha però un limite: gli invarianti sono condizioni
necessarie, e dicono che il montaggio può essere giusto, non che lo sia.

## Il metodo

`````{tab} Elementare
Replicare un paper è come montare un mobile avendo soltanto la fotografia del
mobile finito, e non le istruzioni. Si procede così.

Uno: fai l'inventario dei pezzi. Quasi ogni paper contiene una figura
dell'architettura e una tabella di numeri, che dicono quanti strati ci sono e
quanto è largo ciascuno. Insieme, la figura e la tabella sono la distinta dei
materiali, cioè l'elenco dei pezzi con le loro misure.

Due: traduci in codice un'equazione alla volta. Di solito le formule di un
paper sono tre o quattro, e ciascuna diventa poche righe di codice. Si procede
in ordine, e non si passa alla formula successiva finché il codice della
precedente non funziona.

Tre: controlla le misure a ogni passo. Dopo ogni pezzo fai entrare un tensore
finto, riempito di numeri a caso, e guardi che forma ha il tensore che esce. È
il metro del falegname: se una misura non corrisponde, l'errore sta in quel
pezzo, e non tre pezzi più avanti.

Quattro: alla fine conta i pezzi. Se il paper dice che il modello ha 86
milioni di parametri e il tuo ne ha 40, hai dimenticato qualcosa. È la verifica
più semplice di tutte, e non richiede di addestrare nulla; [non si accorge però
di un pezzo montato al contrario, che ha le stesse viti di quello
giusto]{.pt-matita}.

Prima di dichiarare finito il mobile, poi, gli si dà una spinta. Un mobile può
stare in piedi anche con un ripiano soltanto appoggiato: da fuori sembra
montato, ma cede al primo peso. Per accorgersene si scuote un fianco e si
guarda quali pezzi si muovono insieme al resto: il pezzo che resta fermo non è
avvitato a niente.

Sul modello la prova è la stessa. Si dà un colpo solo a partire dall'uscita,
cioè si esegue un solo calcolo all'indietro delle correzioni, e si guarda se il
colpo è arrivato fino a ogni singolo pezzo. I pezzi che non l'hanno sentito non
impareranno mai niente, perché la correzione non li raggiunge. Senza la
spinta, il ripiano appoggiato si scopre soltanto dopo tre giorni di un
addestramento che non porta da nessuna parte.

Se in negozio è esposto lo stesso mobile, montato dal fabbricante, la prova più
severa è metterlo accanto al tuo. Un ripiano montato al contrario ha le stesse
viti e le stesse misure di quello giusto, e quindi né il metro né il conteggio
dei pezzi se ne accorgono; accanto all'originale, invece, l'errore salta
all'occhio. Nel caso del modello, si danno al tuo e a quello già montato gli
stessi pesi e la stessa immagine, e si controlla che escano gli stessi numeri.

Finché le misure e il conteggio dei pezzi non tornano, e finché la spinta non
arriva a tutti i pezzi, è prematuro chiedersi se il modello funzioni bene
quanto quello della fotografia. Superate queste prove comincia la parte
difficile, cioè ottenere gli stessi risultati del paper.
`````

`````{tab} Superiore
Il procedimento parte da un inventario dei componenti, cioè della struttura e
delle dimensioni che il paper dichiara, e traduce in codice un'equazione alla
volta. A ogni passo si verificano gli invarianti seguenti, nessuno dei quali
richiede di addestrare il modello:

1. **Invariante di forma.** Ogni modulo definisce una mappa
   $f: \mathbb{R}^{d_{\text{in}}} \to \mathbb{R}^{d_{\text{out}}}$, e se ne
   verifica il tipo facendogli attraversare un tensore casuale della forma
   dichiarata nel paper. Un `assert` sulla forma del tensore in uscita è un
   test unitario a costo zero.
2. **Invariante di conteggio.** Il numero di parametri è una funzione in forma
   chiusa del numero di strati, delle larghezze e della dimensione dell'MLP
   (nel caso del ViT anche della dimensione della patch e della risoluzione), e
   i paper lo dichiarano. Uno scarto grande (43 milioni invece di 86) indica un
   blocco mancante o una dimensione sbagliata. Viceversa, un conteggio che
   coincide all'unità esclude gli errori che cambiano il numero di parametri,
   e soltanto quelli: non rileva un errore nel numero di teste, nell'ordine
   delle operazioni o nella posizione dei residui.
3. **Invariante di gradiente.** Dopo un `backward()` su una loss fittizia deve
   valere `p.grad is not None` per ogni parametro restituito da
   `named_parameters()`. Il controllo rileva un ramo staccato per errore con
   `detach()`, o un sotto-modulo che il `forward` non usa mai. Non rileva
   invece un peso creato con `torch.tensor(...)` al posto di `nn.Parameter`:
   quel peso non compare fra i parametri, e il controllo non lo vede. Lo trova
   l'invariante di conteggio, che dà un numero più basso del dovuto. Un
   gradiente `not None` può inoltre essere nullo (una ReLU che non si attiva
   mai produce gradienti nulli), per cui conviene controllare anche
   `p.grad.abs().sum()`. Questi difetti emergono qui, e non dopo tre giorni di
   un addestramento che non converge.
4. **Invariante di equivalenza.** A parità di pesi, l'uscita deve coincidere
   con quella di un'implementazione di riferimento, quando ne esiste una. Dei
   quattro controlli è l'unico che rileva una normalizzazione posta dopo
   l'attenzione anziché prima, un residuo spostato o un dettaglio che il paper
   non dichiara. In assenza di un riferimento ne resta una forma minima,
   l'indipendenza fra gli esempi: in modalità `eval()` l'uscita di un esempio
   non deve cambiare quando cambiano gli altri esempi del batch.

[Gli invarianti sono condizioni necessarie, non sufficienti]{.pt-matita}: se
sono soddisfatti tutti e quattro, dicono soltanto che l'implementazione può
essere quella del paper. Solo a quel punto ha senso confrontare i risultati
numerici, ed è da lì che comincia la parte difficile.
`````

## Il caso: il Vision Transformer

Proviamo il metodo su un modello molto più grande di quelli usati finora, e su
un paper che ritorna nella {doc}`sezione sulla multimodalità
</Transformers/multimodalita>`: *An Image is Worth 16x16 Words*
{cite}`dosovitskiy2021image`, uscito su arXiv nel 2020 e presentato alla
conferenza ICLR nel 2021. Il paper ha mostrato che un Transformer applicato
direttamente ai riquadri di un'immagine, senza convoluzioni, compete con le
reti convoluzionali nella classificazione, a condizione di essere prima
pre-addestrato su moltissimi dati.

È un buon caso di studio, perché l'architettura si scrive in quattro equazioni
e i numeri da verificare sono pubblicati. Le forme, il conteggio dei parametri
e i gradienti di questo modello si possono controllare senza averne compreso la
teoria, ma solo il confronto con un'implementazione di riferimento dice se il
montaggio è anche quello giusto.

La prima equazione del paper costruisce la sequenza d'ingresso. L'immagine si
divide in riquadri che non si sovrappongono, detti **patch** (in italiano si
direbbe quadratini, ma nel codice si incontra la parola inglese). Ogni patch si
appiattisce in una fila di numeri, e una matrice $\mathbf{E}$, la stessa per
tutte le patch, trasforma questa fila in un vettore di $D$ numeri.

In testa alla sequenza si aggiunge poi un vettore che non viene dall'immagine,
il **token di classe** (*class token*), i cui numeri si imparano durante
l'addestramento come quelli dei pesi. Infine a ogni vettore si somma un vettore
di posizione, perché le patch, una volta tolte dalla griglia, non porterebbero
più con sé il posto che occupavano: senza la posizione il modello non saprebbe
quale patch stava in alto a sinistra.

Nel paper l'equazione è la seguente, dove le parentesi quadre mettono i vettori
uno accanto all'altro e la somma finale aggiunge le posizioni:

$$
\mathbf{z}_0 = [\, \mathbf{x}_{\text{class}} ;\;
\mathbf{x}_p^{1}\mathbf{E} ;\; \mathbf{x}_p^{2}\mathbf{E} ;\; \dots ;\;
\mathbf{x}_p^{N}\mathbf{E} \,] + \mathbf{E}_{\text{pos}}
$$

dove $\mathbf{x}_p^{i}$ è la $i$-esima patch appiattita, $\mathbf{E} \in
\mathbb{R}^{(P^2 \cdot C) \times D}$ è la proiezione lineare, comune a tutte le
patch, $D$ è la lunghezza dei vettori prodotti dalla proiezione (nel codice
`d_modello`), $\mathbf{x}_{\text{class}}$ è il token di classe, posto in testa
alla sequenza, ed $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$
sono le codifiche di posizione.

Con immagini di $224 \times 224$ pixel, patch di lato $P = 16$ e $C = 3$ canali
di colore (il rosso, il verde e il blu di cui è fatta ogni foto) si ottengono
$N = (224/16)^2 = 196$ patch, ciascuna di $16 \cdot 16 \cdot 3 = 768$ numeri.
Il numero delle patch è un quadrato perché l'immagine è una griglia: su una
riga stanno $224/16 = 14$ patch, le righe sono altrettante, e quindi in tutto
le patch sono $14 \times 14$.

Si noti che il $768$ appena calcolato ($16 \cdot 16 \cdot 3$, i numeri di una
patch) e il $768$ che comparirà nel codice come `d_modello` sono due quantità
diverse, che qui coincidono per caso. Il primo è la lunghezza
del vettore che entra nella proiezione; il secondo, la lunghezza di quello che
ne esce, è una scelta degli autori del paper. Quando coincidono, come in questo
caso, la proiezione non cambia la quantità di numeri; con patch da $32$ pixel,
invece, il primo diventerebbe $3072$ e il secondo resterebbe $768$.

In PyTorch la stessa equazione si scrive così:

```python
import torch
from torch import nn

class IncorporazionePatch(nn.Module):
    """Equazione 1 del paper: da immagine a sequenza di token."""

    def __init__(self, canali=3, patch=16, d_modello=768, immagine=224):
        super().__init__()
        n_patch = (immagine // patch) ** 2                    # 196

        # Il trucco: una convoluzione con kernel = stride = patch È la
        # proiezione lineare delle patch appiattite, calcolata tutta insieme.
        self.proiezione = nn.Conv2d(canali, d_modello,
                                    kernel_size=patch, stride=patch)

        # come nel codice di riferimento: classe a zero, posizioni piccole
        self.token_classe = nn.Parameter(torch.zeros(1, 1, d_modello))
        self.posizioni = nn.Parameter(
            0.02 * torch.randn(1, n_patch + 1, d_modello))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.proiezione(x)                    # (B, 3, 224, 224) -> (B, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)          #                  -> (B, 196, 768)
        cls = self.token_classe.expand(B, -1, -1) #                     (B, 1, 768)
        x = torch.cat([cls, x], dim=1)            #                  -> (B, 197, 768)
        return x + self.posizioni                 # broadcast su tutto il batch
```

Nel metodo `forward` i commenti a destra riportano la forma del tensore dopo
ogni riga: sono il controllo delle forme a ogni passo, scritto accanto al
codice. $B$ è la dimensione del batch, cioè il numero di immagini elaborate
insieme, e resta la stessa lungo tutto il percorso.

All'ingresso il tensore ha forma $(B, 3, 224, 224)$, cioè contiene $B$ immagini
a tre canali da $224 \times 224$ pixel. La convoluzione produce
$(B, 768, 14, 14)$: la griglia si riduce a $14 \times 14$ patch, ciascuna
descritta ora da $768$ componenti. La riga successiva appiattisce la griglia e
scambia due assi, e si ottiene $(B, 196, 768)$, cioè $196$ patch in fila,
ciascuna di $768$ componenti. Con l'aggiunta del token di classe si arriva a
$(B, 197, 768)$, la forma che il modello mantiene identica in tutti e dodici i
blocchi successivi.

Due righe del codice richiedono una spiegazione: la convoluzione e il token di
classe.

`````{tab} Elementare
La convoluzione funziona come una mascherina di cartone con un buco quadrato,
appoggiata sopra la foto. Dai pixel che si vedono attraverso il buco si ricava
un piccolo gruppo di numeri; poi la mascherina scatta più in là e si ricomincia.
`nn.Conv2d` fa questo, e ha due impostazioni: quanto è largo il buco
(`kernel_size`) e di quanto scatta la mascherina ogni volta (`stride`).

Il paper chiede di tagliare l'immagine in quadratini e di proiettare ciascuno
di essi. Eseguita alla lettera, la richiesta comporta tre operazioni:
ritagliare i quadratini, impilarli e moltiplicare la pila. Con un buco largo
sedici pixel e uno scatto anch'esso di sedici, invece, l'operazione è una
sola. La mascherina si sposta ogni volta di quanto è larga, quindi ogni
quadratino passa sotto il buco una volta sola, e nessun pixel ci passa due
volte.

[I due modi calcolano la stessa cosa]{.pt-matita}. Usano quasi gli stessi
numeri da imparare: la mascherina ne ha in più soltanto uno per ogni numero che
produce, una piccola correzione fissa. Eseguono anche gli stessi prodotti,
sistemati in due ordini diversi, e per passare dall'uno all'altro basta
riordinare i numeri da imparare.

Cambia soltanto il lavoro intorno al calcolo. Chi ritaglia stacca tutti e 196
i quadratini e li mette da parte, cioè si ritrova sul tavolo una seconda foto,
fatta a pezzi e grande quanto la prima, e solo dopo esegue la moltiplicazione;
la mascherina, invece, legge i quadratini dove stanno, ed è quindi più veloce.

La pila dei ritagli occupa quanto la foto soltanto finché la mascherina scatta
di quanto è larga. Se con un buco da sedici pixel la si fa scattare di otto, lo
stesso pixel finisce dentro più ritagli: su ogni riga ne entrano ventisette
invece di quattordici, in tutto quasi quattro volte tanti, e la pila diventa
3,7 volte la foto.

Veniamo al token di classe. Sopra la pila dei 196 ritagli si mette un foglio
che non contiene niente dell'immagine. Il foglio è lo stesso per ogni foto che
arriva sul tavolo, e il suo contenuto lo decide l'addestramento, come accade
per un peso qualunque della rete. Mentre attraversa la rete, quel foglio
raccoglie qualcosa da tutti gli altri, e alla fine la risposta si legge lì: è
come il verbale di una riunione, che riporta la sostanza di ciò che i
partecipanti si sono detti senza essere uno di loro.

Allo stesso modo si imparano i cartellini delle posizioni. A ciascuno dei 197
posti della pila (i 196 ritagli più il foglio) è attaccato un cartellino, che
indica da quale punto della foto veniva il quadratino.

I cartellini sono tanti quanti i posti, e questo legame crea un problema quando
le foto cambiano misura. Se dai foto da 384 pixel a un modello addestrato su
foto da 224, ti ritrovi sul tavolo 576 quadratini (24 per riga invece di 14) e
in mano soltanto 197 cartellini, mentre ne servirebbe uno per ogni quadratino,
più quello del foglio. Stampare cartellini nuovi, vuoti, vorrebbe dire buttare
via le posizioni che il modello aveva imparato. Si prendono allora i cartellini
che ci sono e si stirano sulla griglia più grande, come si ingrandisce una
cartina: quelli che mancano si ricavano dai vicini.

Al foglio, infine, c'è un'alternativa: non si mette nessun foglio in cima, e
alla fine si fa la media delle risposte dei 196 ritagli. Questa soluzione
funziona altrettanto bene a una condizione, scritta in fondo al paper e non nel
testo principale: bisogna cambiare la lunghezza dei passi con cui il modello si
corregge mentre impara, cioè il *learning rate*. Con i passi di prima i
risultati peggiorano, e chi non ha letto quella riga conclude che l'alternativa
non funzioni, mentre ha soltanto lasciato i passi com'erano.
`````

`````{tab} Superiore
**L'equivalenza.** Proiettare le patch appiattite significa calcolare
$\mathbf{x}_p^{i}\mathbf{E}$ con $\mathbf{E} \in \mathbb{R}^{(P^2C) \times D}$
per ogni $i$. Una `Conv2d` con `kernel_size = stride = P` calcola, in ogni
posizione della finestra (le posizioni non si sovrappongono), il prodotto
scalare tra la finestra e ciascuno dei $D$ filtri: usa cioè gli stessi $P^2C
\cdot D$ coefficienti, disposti in un altro ordine. [La `Conv2d` coincide con
la proiezione anche nei parametri, a meno del bias]{.pt-matita}: ha $D$
parametri di bias che l'equazione 1 non scrive (la tabella dei parametri per
strato, in «Verificare senza addestrare», li include), e con il bias la
proiezione è affine anziché lineare.

Per passare dall'una all'altra basta portare il filtro da $(D, C, P, P)$ a
$(D, P^2C)$, seguendo lo stesso ordine (canale, riga, colonna) con cui si
appiattiscono le patch. La differenza sta nell'esecuzione, affidata a un kernel
ottimizzato invece che a `unfold` seguito da `nn.Linear`. Con patch non
sovrapposte `unfold` non duplica alcun pixel: il tensore che materializza ha
tanti elementi quanti l'immagine di partenza ($B \cdot P^2C \cdot N = B \cdot C
\cdot 224^2$), per cui ciò che si risparmia è la copia, non un'esplosione della
memoria. L'esplosione si verifica quando il passo è minore della finestra,
perché allora lo stesso pixel cade in più finestre; con $P = 16$ e passo $8$,
ad esempio, il tensore intermedio è già $3{,}7$ volte l'immagine.

**Token di classe e posizioni.** Entrambi sono `nn.Parameter`, cioè vengono
appresi. $\mathbf{x}_{\text{class}}$ è il vettore da cui l'equazione 4 legge
l'uscita; le codifiche di posizione sono *apprese*, e non sinusoidali come nel
Transformer originale {cite}`vaswani2017attention`, dove gli autori avevano
verificato che i due tipi danno risultati quasi identici. Lo studio di
ablazione del ViT (appendice D.4) trova differenze trascurabili fra codifiche
apprese a una dimensione, a due dimensioni e relative ($0{,}642$, $0{,}640$ e
$0{,}640$ di accuratezza lineare 5-shot su ImageNet con ViT-B/16), mentre senza
alcuna codifica l'accuratezza scende a $0{,}614$. In altri termini,
l'informazione di posizione serve, ma la forma della codifica conta poco.

Ne seguono due conseguenze pratiche. La prima è che la lunghezza di
$\mathbf{E}_{\text{pos}}$ dipende dalla risoluzione, quindi per cambiare la
dimensione dell'immagine bisogna interpolare le codifiche: crearne di nuove,
della lunghezza giusta, vorrebbe dire perdere le posizioni apprese. La seconda
riguarda l'alternativa al token di classe, il *global average pooling* sui
token delle patch: funziona altrettanto bene, ma richiede un learning rate
diverso, e il paper riporta questo dettaglio soltanto in appendice. Sono note
di questo tipo a far fallire le repliche.
`````

Le equazioni 2 e 3 descrivono il blocco che il modello ripete dodici volte. Vi
compaiono tre sigle e due termini che la {doc}`sezione sulla struttura del
Transformer </Transformers/architettura>` spiega per esteso; per ora basta una
riga per ciascuno.

Il modulo in cui ogni patch raccoglie informazione dalle altre è l'attenzione
multi-testa, indicata nel paper con MSA. MLP è una coppia di strati come quelli
già visti, che elabora una posizione alla volta. LN è la *LayerNorm*, che
riporta i numeri su una scala adatta prima di passarli agli altri due moduli.
Si chiama *pre-norm* la scelta di normalizzare prima dei due moduli, e non
dopo. La connessione residua è il `+ z` alla fine di ciascuna riga: l'uscita
del modulo non sostituisce l'ingresso ma gli si somma, e così il segnale
originale ha sempre una via diretta per arrivare fino in fondo.

$$
\begin{aligned}
\mathbf{z}'_{\ell} &= \text{MSA}\big(\text{LN}(\mathbf{z}_{\ell-1})\big) + \mathbf{z}_{\ell-1}, \\
\mathbf{z}_{\ell}  &= \text{MLP}\big(\text{LN}(\mathbf{z}'_{\ell})\big) + \mathbf{z}'_{\ell},
\end{aligned}
\qquad \ell = 1 \dots L
$$

dove $\mathbf{z}_{\ell}$ è la sequenza degli $N+1$ vettori all'uscita del blocco
$\ell$ ($\mathbf{z}_0$ è quella dell'equazione 1), $\mathbf{z}'_{\ell}$ è il
valore intermedio dopo l'attenzione, e $L = 12$ è il numero dei blocchi.
L'equazione 4, infine, legge la risposta dal solo token di classe, dopo
un'ultima normalizzazione. In formula si scrive
$\mathbf{y} = \text{LN}(\mathbf{z}_L^0)$, dove l'indice alto $0$ indica la
prima posizione della sequenza, cioè quella del token di classe.

```python
class BloccoTransformer(nn.Module):
    """Equazioni 2 e 3: attenzione multi-testa e MLP, entrambe pre-norm."""

    def __init__(self, d_modello=768, teste=12, d_mlp=3072, dropout=0.1):
        super().__init__()
        # eps=1e-6 come nel riferimento; il default di PyTorch e' 1e-5
        self.norm1 = nn.LayerNorm(d_modello, eps=1e-6)
        self.attenzione = nn.MultiheadAttention(d_modello, teste,
                                                dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_modello, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(d_modello, d_mlp),
            nn.GELU(),                       # il paper usa GELU, una ReLU smussata
            nn.Dropout(dropout),
            nn.Linear(d_mlp, d_modello),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attenzione(h, h, h, need_weights=False)[0]   # residuo 1
        x = x + self.mlp(self.norm2(x))                           # residuo 2
        return x
```

Nel blocco si nascondono due trappole. La prima riguarda
`nn.MultiheadAttention`, che restituisce una coppia di valori, l'uscita e i
pesi dell'attenzione: senza il `[0]`, che conserva soltanto l'uscita, la somma
con il residuo produce un errore di tipo difficile da interpretare.

La seconda trappola è `batch_first=True`, che non è il valore predefinito.
Senza questa opzione il modulo si aspetta i tre assi nell'ordine (posizione,
esempio, numeri), e non nell'ordine (esempio, posizione, numeri). Dimenticarla
non solleva alcuna eccezione, perché l'attenzione conserva le forme e la somma
con il residuo va a buon fine lo stesso: il modello gira, ma ogni patch
raccoglie informazione dalle patch che occupano lo stesso posto nelle altre
immagini del batch, invece che dalle altre patch della propria immagine.
Lo scopre la prova dell'indipendenza fra gli esempi, che compare in
«Verificare senza addestrare» insieme alla verifica del modello intero.

## Verificare senza addestrare

Per la variante **ViT-Base** la tabella 1 del paper dichiara $12$ strati,
dimensione nascosta $768$ (la $D$ dell'equazione 1), dimensione dell'MLP
$3072$, $12$ teste di attenzione e 86 milioni di parametri. Nel codice abbiamo
copiato i primi quattro numeri, ma non il quinto, che da essi dipende solo in
parte: il numero di parametri è determinato dagli strati, dalla dimensione
nascosta e dalla dimensione dell'MLP (e anche da patch e risoluzione, che la
tabella non riporta), ma non dal numero di teste. La ragione è che le teste si
dividono le colonne di ciascuna proiezione: dodici teste da sessantaquattro
colonne ne usano in tutto settecentosessantotto, quante ne userebbe una testa
sola.

Il conteggio richiede trenta secondi, senza una GPU e senza dati, e verifica
quelle dimensioni; le teste e l'ordine delle operazioni, invece, si
controllano in un altro modo.

```python
modello = nn.Sequential(
    IncorporazionePatch(),
    *[BloccoTransformer() for _ in range(12)],
)

finto = torch.randn(2, 3, 224, 224)               # due immagini finte
uscita = modello(finto)
print(uscita.shape)                                # torch.Size([2, 197, 768])

n_parametri = sum(p.numel() for p in modello.parameters() if p.requires_grad)
print(f"{n_parametri:,}")                          # 85,797,120
```

Il conteggio è coerente con il paper. Ripeterlo a mano, almeno una volta,
rivela ogni svista che cambia il numero di parametri, come un blocco in meno o
una dimensione sbagliata:

| Pezzo | Formula | Parametri |
|---|---|---|
| Proiezione delle patch | $768 \cdot 768 + 768$ | $590\,592$ |
| Token di classe | $768$ | $768$ |
| Codifiche di posizione | $197 \cdot 768$ | $151\,296$ |
| Attenzione, per blocco | $4 \cdot (768^2 + 768)$ | $2\,362\,368$ |
| MLP, per blocco | $2 \cdot 768 \cdot 3072 + 3072 + 768$ | $4\,722\,432$ |
| Due LayerNorm, per blocco | $2 \cdot 2 \cdot 768$ | $3\,072$ |
| **Un blocco intero** | $2\,362\,368 + 4\,722\,432 + 3\,072$ | $7\,087\,872$ |
| **12 blocchi** | $12 \cdot 7\,087\,872$ | $85\,054\,464$ |
| **Totale** | $590\,592 + 768 + 151\,296 + 85\,054\,464$ | $\mathbf{85\,797\,120}$ |

Nella prima riga della tabella il $768$ a sinistra è il numero di valori che
entrano nella proiezione ($16 \cdot 16 \cdot 3$), quello a destra il numero di
valori che ne escono (`d_modello`).

In due righe compare un fattore che va giustificato. Il **4** dell'attenzione
conta quattro proiezioni della stessa forma, $768 \times 768$ più il bias: tre
producono le tre versioni di ogni elemento che l'attenzione mette in gioco (le
*query*, le *chiavi* e i *valori*), la quarta ricompone l'uscita delle teste.
Il **2** della LayerNorm viene dal fatto che una normalizzazione, dopo aver
riportato i numeri su una scala standard, li riscala con due parametri appresi
per ogni componente, un moltiplicatore e uno spostamento. Sono quindi due
numeri per ciascuna delle $768$ componenti, e poiché ogni blocco contiene due
normalizzazioni si ottiene $2 \cdot 2 \cdot 768$.

Il totale è poco meno di $86$ milioni, il numero dichiarato dal paper. Il
nostro calcolo, però, si è fermato prima dei due componenti finali che servono
per avere un modello completo. Il primo è la LayerNorm dell'equazione 4, che
come ogni altra LayerNorm del modello ha $2 \cdot 768 = 1\,536$ parametri. Il
secondo è la **testa di classificazione** (*classification head*), cioè lo
strato che dai 768 numeri del token di classe ricava un punteggio per ciascuna
delle $K$ classi. I suoi parametri sono $768 \cdot K$ pesi, uno per ogni coppia
formata da una componente e una classe, più $K$ bias, uno per classe.

La verifica si può quindi completare su `torchvision.models.vit_b_16`, che è lo
stesso modello con $K = 1000$ classi:

$$
85\,797\,120 + 1\,536 + (768 \cdot 1000 + 1000) = 86\,567\,656,
$$

un totale che coincide fino all'ultima cifra con il numero di parametri di quel
modello. Il confronto si fa con torchvision e non con il paper, che dà un
numero arrotondato ai milioni: un conteggio esatto si può confrontare solo con
un modello di cui si possono contare i parametri. Anche il $+K$ finale conta:
dimenticare i mille bias della testa darebbe un totale inferiore di mille
parametri, e in una verifica esatta all'unità mille parametri di differenza
si vedono.

Se invece il nostro conteggio fosse stato vicino ai $43$ milioni, il primo
sospetto sarebbe un modello con sei blocchi invece di dodici, che ha
$43\,269\,888$ parametri; se fosse stato vicino ai $170$ milioni, un numero di
blocchi raddoppiato.

La libreria `torchinfo` esegue lo stesso controllo strato per strato:

```python
from torchinfo import summary
summary(modello, input_size=(1, 3, 224, 224),
        col_names=["input_size", "output_size", "num_params"])
```

La funzione stampa una tabella con una riga per strato, che indica la forma in
ingresso, la forma in uscita e il numero di parametri dello strato, e in fondo
la somma. La tabella serve in due casi: quando la catena delle forme si
interrompe, per vedere in quale riga la forma smette di combaciare, e quando il
totale non torna, per capire in quale blocco si sono persi dei parametri. Sul
nostro modello il riepilogo in fondo alla tabella riporta
`Total params: 85,797,120`, lo stesso numero del calcolo a mano, questa volta
preceduto dal dettaglio di dove si trova ciascun componente.

Le forme e il conteggio non rilevano le sviste che lasciano invariati i numeri:
una normalizzazione posta dopo l'attenzione invece che prima, un residuo
spostato, un dettaglio che il paper non scrive, gli assi scambiati di
`batch_first`. Per scoprirle serve il confronto con un'implementazione di
riferimento, che per il ViT è `vit_b_16` di torchvision. Si copiano i suoi pesi
nel nostro modello, componente per componente, si dà ai due modelli la stessa
immagine, e le uscite dei dodici blocchi devono coincidere. Il riferimento non
ha bisogno di essere addestrato, perché si confronta il montaggio e non
l'addestramento.

```python
from torchvision.models import vit_b_16

torch.manual_seed(0)
riferimento = vit_b_16().eval()       # pesi a caso: si confronta il montaggio


def copia_pesi(nostro, rif):
    """Porta nel nostro modello i pesi del riferimento, pezzo per pezzo."""
    with torch.no_grad():
        nostro[0].proiezione.weight.copy_(rif.conv_proj.weight)
        nostro[0].proiezione.bias.copy_(rif.conv_proj.bias)
        nostro[0].token_classe.copy_(rif.class_token)
        nostro[0].posizioni.copy_(rif.encoder.pos_embedding)
        for b, r in zip(nostro[1:], rif.encoder.layers):
            coppie = [(b.norm1, r.ln_1), (b.norm2, r.ln_2),
                      (b.attenzione.out_proj, r.self_attention.out_proj),
                      (b.mlp[0], r.mlp[0]), (b.mlp[3], r.mlp[3])]
            for mio, suo in coppie:
                mio.weight.copy_(suo.weight)
                mio.bias.copy_(suo.bias)
            b.attenzione.in_proj_weight.copy_(r.self_attention.in_proj_weight)
            b.attenzione.in_proj_bias.copy_(r.self_attention.in_proj_bias)


def scarto(nostro, rif, immagini):
    """La differenza massima fra le uscite dei dodici blocchi."""
    catturato = {}
    gancio = rif.encoder.ln.register_forward_hook(
        lambda modulo, ingresso, uscita: catturato.update(z=ingresso[0]))
    with torch.no_grad():
        rif(immagini)                 # il gancio prende l'uscita dei blocchi
        gancio.remove()
        return (nostro(immagini) - catturato["z"]).abs().max().item()


copia_pesi(modello, riferimento)
modello.eval()
immagini = torch.randn(2, 3, 224, 224)
prima = scarto(modello, riferimento, immagini)
for m in modello.modules():
    if isinstance(m, nn.LayerNorm):
        m.eps = 1e-5                      # il default di PyTorch
dopo = scarto(modello, riferimento, immagini)
print(f"scarto dal riferimento:      {prima:.1e}")
print(f"con le LayerNorm a eps=1e-5: {dopo:.1e}")

# senza un riferimento: un esempio non deve dipendere dagli altri del batch
x = torch.randn(4, 197, 768)
sbagliato = BloccoTransformer().eval()
sbagliato.attenzione.batch_first = False      # la seconda trappola
casi = (("batch_first=True ", modello[1]), ("batch_first=False", sbagliato))
with torch.no_grad():
    for nome, blocco in casi:
        uguale = torch.allclose(blocco(x)[:1], blocco(x[:1]), atol=1e-5)
        print(f"un esempio non dipende dagli altri, {nome}: {uguale}")
```

```text
scarto dal riferimento:      0.0e+00
con le LayerNorm a eps=1e-5: 4.5e-02
un esempio non dipende dagli altri, batch_first=True : True
un esempio non dipende dagli altri, batch_first=False: False
```

Con le LayerNorm impostate come nel riferimento lo scarto è zero, cifra per
cifra, e quindi il montaggio coincide con quello del riferimento. Con il valore
predefinito di PyTorch, cioè con `eps` pari a $10^{-5}$ invece che a
$10^{-6}$, lo scarto sale a qualche centesimo. [Il confronto rivela così un
dettaglio che il paper non dichiara e che il conteggio non può
vedere]{.pt-matita}, perché `eps` non è un parametro.

Quando un riferimento non c'è, resta la prova minima. Con `batch_first`
sbagliato le forme, il conteggio e i gradienti tornano lo stesso, ma la prova
dell'indipendenza fra gli esempi fallisce.

## Quando i numeri non tornano

Verificata l'architettura, resta da capire se si ottengono anche i risultati
del paper. [Riprodurre la *struttura* di un paper richiede qualche ora;
riprodurne i risultati spesso non è possibile]{.pt-matita}, e non per colpa di
chi ci prova.

Il ViT è un esempio tipico di questa differenza. La tesi del paper è che
l'architettura raggiunge o supera le reti convoluzionali (le CNN, la famiglia
di modelli per immagini del {doc}`capitolo sul deep learning
</DeepLearning/overview>`) solo se viene prima addestrata su quantità enormi di
dati e soltanto dopo rifinita sul compito che interessa. Questa prima fase si
chiama **pre-addestramento** (*pretraining*). Il nome indica soltanto l'ordine
delle fasi: nel ViT, ad esempio, le immagini del
pre-addestramento hanno ancora la loro etichetta, mentre sul testo la stessa
procedura si svolgerà senza che nessuno etichetti niente.

Nel paper quei dati sono ImageNet-21k, quattordici milioni di immagini divise
in ventunomila categorie, oppure JFT-300M, un insieme interno a Google di
trecento milioni di immagini in diciottomila categorie, mai rese pubbliche.
Addestrato da zero sul solo ImageNet-1k con la procedura del paper, lo stesso
codice ottiene risultati inferiori a quelli delle reti convoluzionali di
dimensione paragonabile, e questo è un *risultato* del paper, non un
fallimento della replica. Il limite, però, dipende anche dalla procedura di
addestramento. Con una *data augmentation* e una regolarizzazione forti, e
senza aggiungere nessuna immagine, DeiT porta la stessa architettura all’81,8%
sul solo ImageNet-1k, e all’83,4% se si aggiunge una distillazione
{cite}`touvron2021training`.

Sapere in anticipo che la riproduzione completa è impossibile permette di
scegliere un obiettivo migliore. Si replica l'architettura, la si verifica
scaricando i pesi che gli autori hanno pubblicato, e si addestra il modello su
un problema alla propria portata, partendo da quei pesi invece che da zero.
Questo modo di partire da pesi già addestrati si chiama *transfer learning*, ed
è l'argomento della {doc}`sezione sul transfer learning
</VisioneArtificiale/classificazione-transfer>`.

Quando invece i numeri dovrebbero tornare e non tornano, i sospetti più
frequenti sono i seguenti:

1. I dati e le trasformazioni. Il ritaglio, la risoluzione, le statistiche di
   normalizzazione e la *data augmentation* (le variazioni casuali applicate
   alle immagini durante l'addestramento) sono spesso descritti in una sola
   riga di appendice.
2. Il programma del learning rate, cioè il modo in cui il passo cambia durante
   l'addestramento. Di solito il learning rate sale lentamente all'inizio (il
   **riscaldamento**, in inglese *warmup*) e poi scende, ad esempio lungo un
   arco di coseno fino a zero; il valore di picco, inoltre, dipende dalla
   dimensione del batch. Un paper che scrive soltanto "lr $= 10^{-3}$"
   omette quindi la maggior parte di queste informazioni.
3. La dimensione del batch e l'accumulo dei gradienti. Chi ha 8 GPU e chi ne ha
   una sola non eseguono lo stesso addestramento, a meno che il secondo non
   accumuli i gradienti.
4. La regolarizzazione, cioè l'insieme dei vincoli che si impongono di
   proposito al modello per rendergli più difficile l'apprendimento. Ne esiste
   una famiglia intera (weight decay, dropout, *label smoothing*, che
   ammorbidisce le etichette invece di darle nette), raccolta nella
   {doc}`sezione su come far funzionare le reti profonde
   </DeepLearning/ottimizzazione-regolarizzazione>`, e un paper che ne omette
   anche uno solo descrive già un altro esperimento.
5. L'inizializzazione, cioè i valori da cui partono i pesi, quando è diversa da
   quella predefinita della libreria.
6. Il protocollo di valutazione: su quale porzione dei dati si misura, in
   quanti modi si ritaglia ogni immagine di prova, e se il numero pubblicato è
   il migliore ottenuto o l'ultimo.
7. Il caso: il seme usato, e quanti semi sono stati provati.

`````{tab} Elementare
Fra questi sospetti, i due da controllare per primi sono i dati con le loro
trasformazioni e il programma del learning rate. La preparazione dei dati è
quasi sempre descritta di fretta, in mezza riga di appendice, eppure un
dettaglio di quella riga può spostare il risultato quanto una modifica
dell'architettura.

Il learning rate non è quasi mai un numero fisso: sale lentamente all'inizio (il
*riscaldamento*) e poi scende nel corso dell'addestramento, quindi chi legge
soltanto il valore di picco copia una piccola parte dell'informazione. Quel
valore di picco, inoltre, è tarato sul vassoio che gli autori avevano a
disposizione, cioè sul batch di esempi che il modello guarda prima di ogni
correzione. Se hai una GPU sola e il paper ne usava otto, il tuo vassoio è
molto più piccolo: la direzione in cui il modello si corregge viene da molti
meno esempi, e un passo lungo come quello del paper si fa quasi alla cieca.

Le soluzioni sono due: accorciare il passo, oppure accumulare le correzioni di
più vassoi piccoli e fare un solo passo alla fine. Questo secondo accorgimento
simula bene un vassoio grande su una macchina piccola, ma non alla perfezione,
perché certi strati si regolano sulla media dei dati che hanno davanti, e
davanti hanno ancora il vassoio piccolo. Per questo chi addestra su scala molto
grande sceglie strati che rimettono in scala ogni esempio separatamente, come
la LayerNorm.

Restano due sviste che non danno alcun segnale mentre accadono. La prima
riguarda il *weight decay*, uno dei freni che si mettono al modello: tira di
continuo i pesi verso lo zero, e di solito agisce sulla maggior parte dei
pezzi, ma non su quelli che servono soltanto a rimettere i numeri in scala.
Frenare anche questi non rompe niente, ma sposta il risultato di poco, in un
verso che dipende dal modello.

La seconda riguarda il righello con cui si misura. Se il paper riporta il
risultato migliore fra molte prove, o la media su più ritagli della stessa foto
di prova, mentre tu riporti l'ultimo numero che hai ottenuto, una parte della
differenza dipende dal modo di misurare e non dal modello.
`````

`````{tab} Superiore
Esaminiamo in dettaglio i punti in cui una replica può allontanarsi
dall'esperimento originale.

**Programma del learning rate.** Una forma molto diffusa è un warmup lineare
per $T_w$ passi, seguito da un decadimento a coseno fino a zero. Il valore di
picco non si può trasferire tra batch di dimensione diversa. Per SGD la
*linear scaling rule* prescrive $\eta \propto B$ {cite}`goyal2017accurate`,
cioè un learning rate proporzionale alla dimensione del batch, con un warmup
che stabilizza l'addestramento nei primi passi. La regola vale finché $B$ resta
sotto una soglia oltre la quale l'accuratezza peggiora rapidamente (circa
$8\,000$ immagini nelle prove degli autori su ImageNet).

Con Adam e AdamW, invece, l'analisi basata sulle equazioni differenziali
stocastiche suggerisce $\eta \propto \sqrt{B}$ {cite}`malladi2022sdes`, insieme
a memorie più corte per le due medie: se il batch si moltiplica per $\kappa$,
$\eta$ si moltiplica per $\sqrt{\kappa}$, $1-\beta_1$ e $1-\beta_2$ per
$\kappa$, ed $\epsilon$ si divide per $\sqrt{\kappa}$. È una regola di
partenza, da ricontrollare sul proprio problema. In ogni caso, un paper che
riporta soltanto $\eta$, senza $B$, warmup e programma del learning rate, non è
replicabile alla lettera.

Nel ViT i valori sono divisi fra la sezione 4.1 e l'appendice (tabella 3):
batch $4096$, warmup lineare di $10\,000$ passi, Adam con $\beta_1 = 0{,}9$ e
$\beta_2 = 0{,}999$, decadimento lineare del learning rate nel
pre-addestramento su JFT e su ImageNet-21k e decadimento a coseno su ImageNet,
weight decay rispettivamente $0{,}1$, $0{,}03$ e $0{,}3$, e su ImageNet anche
il *gradient clipping* a norma globale $1$.

**Accumulo dei gradienti.** Il batch efficace è
$B_{\text{eff}} = B_{\text{micro}} \times k \times n_{\text{GPU}}$, dove $k$ è
il numero di passi di accumulo: si eseguono $k$ `backward()` e un solo
`optimizer.step()`, e se la riduzione della loss è la media bisogna dividere la
loss per $k$. L'accumulo, però, non equivale del tutto a un vero batch grande,
perché le statistiche della batch normalization restano calcolate sul
micro-batch; per questo i lavori che addestrano su scala molto grande
preferiscono LayerNorm o GroupNorm.

**Weight decay.** Per convenzione il weight decay non si applica ai bias e ai
parametri di normalizzazione; in PyTorch l'esclusione si ottiene passando ad
AdamW due *parameter group* distinti, uno dei quali con `weight_decay=0`.
L'effetto della scelta dipende dal modello. Su ResNet-50 l'esclusione sposta
l'accuratezza di qualche centesimo o decimo di punto: nell'ablazione di He
e colleghi (la loro tabella 4), se l'esclusione si aggiunge alle tecniche
precedenti, l'accuratezza scende di $0{,}03$ punti con batch $256$ e di
$0{,}34$ con batch $1024$ {cite}`he2019bag`. Per gli altri modelli non c'è una
cifra di riferimento affidabile.

**Protocollo di valutazione.** Se il paper usa una media esponenziale dei pesi
(EMA) o la *test-time augmentation*, oppure riporta la metrica migliore sulla
validazione invece dell'ultima, il confronto con un addestramento privo di
questi accorgimenti mostra una differenza sistematica che non dipende in alcun
modo dall'architettura.
`````

Il metodo di lavoro è quello della {doc}`sezione sul flusso di lavoro
<flusso-di-lavoro>`: si verifica un sospetto alla volta, e si registra. La
difficoltà di riprodurre i risultati, del resto, è un problema noto e studiato,
e la comunità ha risposto con le *reproducibility checklist* adottate dalle
grandi conferenze, che chiedono agli autori di dichiarare questi punti
{cite}`pineau2021improving`.

### Il diario, che è la metà che nessuno scrive

Quel «si registra» merita più di due parole, perché è la pratica che distingue
tre giorni di lavoro da tre giorni di lavoro sprecati. La forma minima è una
riga per ogni esperimento, scritta prima di avviarlo:

> *Esperimento 7. Ipotesi: la differenza viene dal warmup, che nel paper è di
> 10k passi e nel mio di 500. Cambio solo quello. Mi aspetto che la loss
> iniziale smetta di impennarsi. Esito: …*

[Tre regole rendono utile questa abitudine, e se ne manca una il diario non
funziona più]{.pt-matita}. La prima è cambiare una cosa alla volta: quando se
ne cambiano due insieme, il risultato non permette di attribuire il merito
all'una o all'altra. La seconda è scrivere l'ipotesi prima del risultato, perché
un'ipotesi scritta dopo si adatta sempre a ciò che è successo, e si finisce per
credere di aver capito. La terza è annotare anche l'esperimento fallito: è la
metà che nessuno scrive, ed è l'unica che impedisce di ripercorrere fra due
settimane la stessa strada senza ricordarsene.

Gli strumenti che tengono traccia degli esperimenti, descritti nel
{doc}`capitolo su MLOps </MLOps/overview>`, rendono tutto questo ricercabile e
condivisibile, e non c'è ragione di non usarli. Registrano bene i parametri e i
numeri, ma non l'unica informazione che non si può ricostruire in seguito, cioè
la ragione per cui si era fatta una prova; quella va scritta a mano.

```{admonition} Onestà intellettuale
:class: note
"Non sono riuscito a riprodurre il risultato" è un esito legittimo, e si
scrive, dicendo quanto ci si è avvicinati, che cosa si è provato e che cosa
mancava. Una replica fallita e documentata è un'informazione utile per tutti,
mentre una replica dichiarata riuscita senza esserlo non lo è. Lo stesso vale
per il proprio lavoro: un risultato che dipende da un seme fortunato non è un
risultato.
```

Il metodo vale più del caso su cui l'abbiamo messo alla prova, e si applica
allo stesso modo a qualunque paper che dichiari un'architettura e dei numeri.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Replicare un paper è il modo più affidabile per capirlo, perché il codice
  non accetta i passaggi vaghi: dove il testo dice «si proietta», il codice
  deve dire con che cosa e con quali misure.
- I passi sono quattro: l'inventario dei pezzi, una formula alla volta, il
  metro del falegname a ogni passo (fai entrare un dato finto e guardi che
  forma ha ciò che esce), il conteggio dei pezzi alla fine.
- Nessuno dei quattro passi richiede di addestrare il modello, né di aver
  capito che cosa fanno i pezzi al loro interno: bastano le misure in entrata e
  in uscita.
- Il conteggio dei pezzi richiede trenta secondi: se il paper dice 86 milioni
  e il tuo conteggio dà 43, hai montato metà del modello. Il conteggio non si
  accorge però di un pezzo montato al contrario, che si vede soltanto mettendo
  il tuo modello accanto a uno già montato, con gli stessi pesi.
- Prima di dichiarare finito il modello, poi, gli si dà una spinta: un colpo a
  partire dall'uscita, guardando se arriva fino a ogni pezzo. I pezzi che
  restano fermi non sono avvitati a niente, e non impareranno mai.
- Riprodurre il montaggio è quasi sempre possibile; riprodurre i risultati
  spesso no, perché mancano i dati o metà delle istruzioni. Dichiararlo fa
  parte del lavoro, e non è un'ammissione di sconfitta.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Replicare un paper è il modo più affidabile per capirlo, perché il codice
  non tollera i passaggi vaghi.
- Il metodo parte dall'inventario dei componenti, traduce un'equazione alla
  volta e a ogni passo verifica gli invarianti, cioè le proprietà che devono
  valere comunque, prima di qualunque addestramento. Gli invarianti sono
  quattro: la forma in uscita, il numero di parametri, il gradiente su ogni
  parametro dopo un `backward()` e l'uscita uguale a quella di un riferimento a
  parità di pesi (o almeno l'indipendenza fra gli esempi del batch). Sono
  condizioni necessarie, non sufficienti.
- Nel ViT una `Conv2d` con `kernel_size = stride = patch` *è* la proiezione
  lineare delle patch, a meno del bias, e riconoscere equivalenze di questo
  tipo è una competenza utile.
- ViT-Base ha $85\,797\,120$ parametri senza la LayerNorm finale e senza la
  testa, che ne aggiunge $768 \cdot K + K$. Il calcolo si rifà a mano e rivela
  ogni svista che cambia il numero di parametri, ma non un errore nel numero di
  teste o nell'ordine delle operazioni. Il confronto con `vit_b_16`, a pesi
  copiati, rileva anche questi errori, e trova l’`eps` delle LayerNorm:
  $10^{-6}$ invece del valore predefinito $10^{-5}$.
- Riprodurre l’architettura è quasi sempre possibile; riprodurre i risultati
  spesso no, a causa di dati non pubblici, iperparametri omessi o hardware
  diverso. Dichiararlo fa parte del lavoro.
```
`````

Il metodo, però, non dice come eseguire velocemente un modello corretto, anche
su più GPU: se ne occupa la sezione {doc}`prestazioni e scala <prestazioni>`.
